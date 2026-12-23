/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Lock-free longest-prefix-match trie in one flat preallocated shared-memory
//! buffer. This `no_std` port of `kernel/bpf/lpm_trie.c` has `2 * max_entries`
//! fixed nodes linked by `u32` indices; intermediate nodes have two children.
//!
//! Concurrency follows the previous C++ implementation.
//! - Lookups take no lock. A writer publishes a built node, or unlinks one,
//!   with a single release store, so readers always walk a well-formed tree.
//! - Freed nodes use a FIFO ring and recycle in order. A lookup snapshots the
//!   ring position; if allocation advanced past it, rewritten nodes may have
//!   affected the walk, so it retries and returns `-EBUSY` after 8 attempts.
//! - Writers are serialized by the robust recovering mutex in the caller.
//!   A writer that dies leaves the tree intact and leaks at most two nodes.
//!
//! All state is caller-owned; no heap, globals or allocation. Checked offsets
//! and indices keep every path panic-free.
use super::{copy_bytes, Data, Key};
use crate::sys::{
    align_up, atomic_load_bytes, atomic_prefix, atomic_store_bytes, fail, View, EBUSY, EEXIST,
    EINVAL, ENOENT, ENOMEM, ENOSPC,
};
use core::cell::Cell;
use core::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicU8, Ordering::*};
const MAX_DATA: usize = 256;
const NIL: u32 = u32::MAX;
const FLAG_IM: u32 = 1; // Intermediate node: no value.
const LOOKUP_ATTEMPTS: u32 = 8;
const MAGIC: u32 = 0x4C50_4D31; // "LPM1".
const NODE_HDR_SIZE: usize = size_of::<NodeHdr>();
const BPF_NOEXIST: u64 = 1; // linux/bpf.h update flags.
const BPF_EXIST: u64 = 2;

/// Fixed node header; key data follows and the inline value starts at `val_off`.
#[repr(C)]
struct NodeHdr {
    child: [AtomicU32; 2],
    prefixlen: AtomicU32,
    flags: AtomicU32,
}
impl NodeHdr {
    fn intermediate(&self) -> bool {
        self.flags.load(Acquire) & FLAG_IM != 0
    }
}

type Node<'a> = (u32, &'a NodeHdr, &'a [AtomicU8]);
/// A writer may need the parent link to promote a leaf's sibling.
struct Path<'a> {
    slot: &'a AtomicU32,
    node: Option<Node<'a>>,
    matched: usize,
    exact: bool,
    parent: Option<(&'a AtomicU32, u32, &'a NodeHdr)>,
}

/// Control block at offset 0. Geometry is immutable after initialization;
/// only writers touch the fresh cursor and FIFO slots. The ring positions
/// remain atomic because readers use them to detect reuse.
#[repr(C)]
#[derive(Default)]
pub(crate) struct Header {
    magic: u32,
    root: AtomicU32,
    fresh: Cell<u32>,
    n_entries: AtomicU64,
    ring_head: AtomicU64,
    ring_tail: AtomicU64,
    value_size: u32,
    max_entries: u32,
    data_size: u32,
    max_prefixlen: u32,
    pool_size: u32,
    nodes_off: usize,
    val_off: usize,
    stride: usize,
    ring_off: usize,
}
const _: () = assert!(NODE_HDR_SIZE == 16);
impl Header {
    /// Checked geometry and total size; malformed parameters return `None`.
    pub(crate) fn layout(plan: &crate::MapPlan) -> Option<(Self, usize)> {
        let (key_size, value_size, max_entries) = (plan.key, plan.size, plan.entries);
        // Mirrors map_init and the public LPM creation limits.
        return_if!(!(5..=4 + MAX_DATA as u32).contains(&key_size), None);
        return_if!(value_size == 0 || max_entries == 0, None);
        let data_size = key_size - 4;
        let pool_size = max_entries.checked_mul(2)?;
        let nodes_off = align_up(size_of::<Header>(), 8)?;
        let val_off = align_up(NODE_HDR_SIZE + data_size as usize, 8)?;
        let stride = align_up(val_off + value_size as usize, 8)?;
        let ring_off = nodes_off.checked_add((pool_size as usize).checked_mul(stride)?)?;
        let total = ring_off.checked_add((pool_size as usize).checked_mul(4)?)?;
        let h = Self {
            magic: MAGIC,
            root: NIL.into(),
            value_size,
            max_entries,
            data_size,
            max_prefixlen: data_size * 8,
            pool_size,
            nodes_off,
            val_off,
            stride,
            ring_off,
            ..Self::default()
        };
        Some((h, total))
    }
}
#[inline(always)]
fn bit(data: &[u8], index: usize) -> usize {
    data.get(index / 8)
        .map_or(0, |b| ((b >> (7 - index % 8)) & 1) as usize)
}
impl Header {
    #[allow(unsafe_code)]
    pub(crate) unsafe fn prefix(&self, key: Key) -> Option<u32> {
        return_if!(key.is_null(), None);
        let mut n = 0u32;
        unsafe { atomic_load_bytes(key, (&raw mut n).cast(), 4) };
        (n <= self.max_prefixlen).then_some(n)
    }
    // Snapshot live keys once, so search and publication use the same bits.
    #[inline(always)]
    #[allow(unsafe_code)]
    unsafe fn key_data<'a>(&self, key: Key, buf: &'a mut [u8]) -> Option<&'a [u8]> {
        let data = buf.get_mut(..self.data_size as usize)?;
        unsafe { atomic_load_bytes(key.add(4), data.as_mut_ptr(), data.len()) };
        Some(data)
    }
    /// # Safety
    /// A non-null base must cover the entire mapped trie for `'a`.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn at<'a>(base: Data) -> Option<View<'a, Self>> {
        unsafe { View::<Self>::new(base) }.filter(|h| h.magic == MAGIC)
    }
}
impl View<'_, Header> {
    #[allow(unsafe_code)]
    fn node(&self, idx: u32) -> Option<Node<'_>> {
        return_if!(idx >= self.pool_size, None);
        let off = self.node_offset(idx);
        // SAFETY: each stride holds an aligned header followed by data_size atomic key bytes.
        unsafe {
            let data = self.slice(off + NODE_HDR_SIZE, self.data_size as usize)?;
            Some((idx, self.slice(off, 1)?.first()?, data))
        }
    }
    #[allow(unsafe_code)]
    fn ring_slot(&self, position: u64) -> Option<&Cell<u32>> {
        // SAFETY: layout reserves one aligned FIFO entry per pool node.
        let ring = unsafe { self.slice(self.ring_off, self.pool_size as usize)? };
        ring.get(position.checked_rem(self.pool_size as u64)? as usize)
    }
}
#[inline(always)]
#[allow(unsafe_code)]
fn prefix_match(data: &[AtomicU8], key: &[u8], bits: u32) -> usize {
    let len = key.len().min(data.len());
    // SAFETY: both spans cover len bytes. Preserve the writer's atomic widths.
    let compare =
        |n| unsafe { atomic_prefix(data.as_ptr().cast(), key.as_ptr(), n, bits as usize) };
    match len {
        4 => compare(4),
        n => compare(n),
    }
}
impl View<'_, Header> {
    fn node_offset(&self, idx: u32) -> usize {
        self.nodes_off + idx as usize * self.stride
    }
    fn value(&self, idx: u32) -> Data {
        self.offset(self.node_offset(idx) + self.val_off)
    }
    /// Fresh nodes first, then the FIFO ring. Under the writer lock, one
    /// counter moves per step; a dead writer leaks at most its handed node.
    fn alloc(&self) -> Option<u32> {
        let fresh = self.fresh.get();
        if fresh < self.pool_size {
            self.fresh.set(fresh + 1);
            return Some(fresh);
        }
        let head = self.ring_head.load(Relaxed);
        return_if!(head == self.ring_tail.load(Relaxed), None);
        let idx = self.ring_slot(head)?.get();
        self.ring_head.store(head + 1, Relaxed);
        // Move head before rewriting; readers checking it discard this walk.
        fence(Release);
        Some(idx)
    }
    /// Queue an already-unlinked node in the FIFO ring.
    fn free(&self, idx: u32) {
        let tail = self.ring_tail.load(Relaxed);
        if let Some(slot) = self.ring_slot(tail) {
            slot.set(idx);
            self.ring_tail.store(tail + 1, Release);
        }
    }
    // Both lock-free walks must finish reading (including any key copy)
    // before checking whether a node was recycled during the walk.
    fn walk(&self, visit: impl Fn(Node<'_>, &mut u32) -> u32) -> Result<u32, i64> {
        for _ in 0..LOOKUP_ATTEMPTS {
            let tail = self.ring_tail.load(Acquire);
            let mut idx = self.root.load(Acquire);
            let mut found = NIL;
            for _ in 0..=self.max_prefixlen {
                let Some(node) = self.node(idx) else { break };
                idx = visit(node, &mut found);
            }
            fence(Acquire);
            if self.ring_head.load(Relaxed) <= tail {
                return (found != NIL).then_some(found).ok_or(-ENOENT);
            }
        }
        Err(-EBUSY)
    }

    // Writers hold the trie lock and supply a checked prefix.
    fn search(&self, key: &[u8], prefix: u32) -> Path<'_> {
        let mut path = Path {
            slot: &self.root,
            parent: None,
            node: None,
            matched: 0,
            exact: false,
        };
        while let Some(node @ (idx, n, data)) = self.node(path.slot.load(Relaxed)) {
            let plen = n.prefixlen.load(Relaxed);
            let matched = prefix_match(data, key, plen.min(prefix));
            if matched != plen as usize || plen == prefix {
                path.matched = matched;
                path.exact = matched == plen as usize;
                path.node = Some(node);
                break;
            }
            path.parent = Some((path.slot, idx, n));
            path.slot = &n.child[bit(key, matched)];
        }
        path
    }
}
impl View<'_, Header> {
    #[allow(unsafe_code)]
    pub(crate) unsafe fn lookup(&self, key: Key, key_prefix: u32, err_out: &mut i32) -> Data {
        let mut wide;
        let buf: &mut [u8] = if self.data_size == 4 {
            &mut [0; 4]
        } else {
            wide = [0; MAX_DATA];
            &mut wide
        };
        let key = some_or_return!(unsafe { self.key_data(key, buf) }, fail(err_out, -EINVAL));
        let result = self.walk(|(idx, n, data), found| {
            let plen = n.prefixlen.load(Acquire);
            let matched = prefix_match(data, key, plen.min(key_prefix));
            return_if!(matched < plen as usize, NIL);
            if !n.intermediate() {
                *found = idx;
            }
            return_if!(matched >= key_prefix as usize, NIL);
            n.child[bit(key, matched)].load(Acquire)
        });
        if result == Err(-EBUSY) {
            crate::shm::lock::skipped();
        }
        result.map_or_else(|err| fail(err_out, err), |idx| self.value(idx))
    }

    #[allow(unsafe_code)]
    pub(crate) unsafe fn first_key(&self, out: Data) -> i32 {
        self.walk(|(idx, n, data), found| {
            if n.intermediate() {
                let left = n.child[0].load(Acquire);
                return_if!(left != NIL, left);
                return n.child[1].load(Acquire);
            }
            *found = idx;
            let prefix = n.prefixlen.load(Acquire);
            unsafe { atomic_store_bytes(out, (&raw const prefix).cast(), 4) };
            unsafe { copy_bytes(out.add(4), data.as_ptr().cast(), data.len()) };
            NIL
        })
        .map_or_else(|err| err as i32, |_| 0)
    }

    /// Insert or update under the writer lock.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn update(&self, key: Key, value: Key, flags: u64) -> i64 {
        let key_prefix = some_or_return!(unsafe { self.prefix(key) }, -EINVAL);
        return_if!(value.is_null() || flags > BPF_EXIST, -EINVAL);
        let mut buf = [0; MAX_DATA];
        let key = some_or_return!(unsafe { self.key_data(key, &mut buf) }, -EINVAL);
        let path = self.search(key, key_prefix);
        let store = |idx| unsafe { copy_bytes(self.value(idx), value, self.value_size as usize) };
        let exact = path.node.filter(|_| path.exact);
        if let Some((idx, _, _)) = exact.filter(|(_, n, _)| !n.intermediate()) {
            return_if!(flags == BPF_NOEXIST, -EEXIST);
            store(idx);
            return 0;
        }
        return_if!(flags == BPF_EXIST, -ENOENT);
        let count = self.n_entries.load(Relaxed);
        return_if!(count >= self.max_entries as u64, -ENOSPC);

        // Initialize both links once, before publishing the node.
        let build = |prefix, flags, children: [u32; 2]| {
            let (idx, n, data) = self.node(self.alloc()?)?;
            for (link, child) in n.child.iter().zip(children) {
                link.store(child, Relaxed);
            }
            n.prefixlen.store(prefix, Relaxed);
            n.flags.store(flags, Relaxed);
            unsafe { atomic_store_bytes(data.as_ptr().cast_mut().cast(), key.as_ptr(), key.len()) };
            Some(idx)
        };
        let (link, top) = if let Some((idx, n, _)) = exact {
            store(idx);
            (&n.flags, 0) // Promote an intermediate node in place.
        } else {
            let mut children = [NIL; 2];
            let at = path.matched;
            if let Some((idx, _, data)) = path.node.filter(|_| at == key_prefix as usize) {
                // The new prefix covers the old node.
                let byte = some_or_return!(data.get(at / 8), -EINVAL).load(Relaxed);
                children[((byte >> (7 - at % 8)) & 1) as usize] = idx;
            }
            let leaf = some_or_return!(build(key_prefix, 0, children), -ENOMEM);
            store(leaf);
            let mut top = leaf;
            if let Some((idx, _, _)) = path.node.filter(|_| at < key_prefix as usize) {
                let mut links = [idx; 2];
                links[bit(key, at)] = leaf;
                top = some_or_return!(build(at as u32, FLAG_IM, links), {
                    self.free(leaf);
                    -ENOMEM
                });
            }
            (path.slot, top)
        };
        // The caller serializes writers. Count before publishing so an
        // interrupted insertion can only overcount, never exceed capacity.
        self.n_entries.store(count + 1, Relaxed);
        link.store(top, Release);
        0
    }

    /// Remove under the writer lock.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn delete(&self, key: Key) -> i64 {
        let key_prefix = some_or_return!(unsafe { self.prefix(key) }, -EINVAL);
        let mut buf = [0; MAX_DATA];
        let key = some_or_return!(unsafe { self.key_data(key, &mut buf) }, -EINVAL);
        self.unlink(self.search(key, key_prefix))
    }
    fn unlink(&self, path: Path<'_>) -> i64 {
        let (idx, n, _) = some_or_return!(path.node, -ENOENT);
        return_if!(!path.exact || n.intermediate(), -ENOENT);
        let [left, right] = n.child.each_ref().map(|c| c.load(Relaxed));
        let branching = left != NIL && right != NIL;
        let child = left.min(right); // NIL sorts last.
        let parent = path
            .parent
            .filter(|(_, _, n)| child == NIL && n.intermediate());
        if branching {
            // Keep the branching prefix, dropping only its value.
            n.flags.store(FLAG_IM, Release);
        } else if let Some((link, _, parent)) = parent {
            let sibling = usize::from(parent.child[0].load(Relaxed) == idx);
            link.store(parent.child[sibling].load(Relaxed), Release);
        } else {
            path.slot.store(child, Release);
        }
        // Restore capacity before a dying writer can publish either node for reuse.
        let count = self.n_entries.load(Relaxed);
        self.n_entries.store(count - 1, Release);
        if let Some((_, p, _)) = parent {
            self.free(p);
        }
        if !branching {
            self.free(idx);
        }
        0
    }
}
#[cfg(test)]
#[allow(unsafe_code)]
pub(crate) unsafe fn entry_count(base: Data) -> u64 {
    unsafe { Header::at(base) }.map_or(0, |h| h.n_entries.load(Relaxed))
}
