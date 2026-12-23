/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Lock-free longest-prefix-match trie in one flat preallocated shared-memory
//! buffer. This `no_std` port of `kernel/bpf/lpm_trie.c` has `2 * max_entries`
//! fixed nodes linked by `u32` indices; intermediate nodes have two children.
//!
//! Concurrency model, identical to the previous C++ implementation:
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
    align_up, atom8, atomic_load_bytes, atomic_prefix, atomic_store_bytes, fail, View, EBUSY,
    EEXIST, EINVAL, ENOENT, ENOMEM, ENOSPC,
};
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
#[forbid(unsafe_code)]
impl NodeHdr {
    fn child(&self, bit: usize) -> &AtomicU32 {
        &self.child[bit & 1]
    }
}

type Node<'a> = (u32, &'a NodeHdr, &'a [AtomicU8]);
/// A writer may need the parent link to promote a leaf's sibling.
struct Path<'a> {
    slot: &'a AtomicU32,
    node: Option<Node<'a>>,
    matched: usize,
    parent: Option<(&'a AtomicU32, u32, &'a NodeHdr)>,
}

/// Control block at offset 0. Geometry is immutable after initialization;
/// the counters are atomic for lock-free readers.
#[repr(C)]
pub(crate) struct Header {
    magic: AtomicU32,
    root: AtomicU32,
    fresh: AtomicU32, // Fresh nodes first, then freed nodes via the ring.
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
#[forbid(unsafe_code)]
impl Header {
    /// Checked geometry and total size; malformed parameters return `None`.
    pub(crate) fn layout(plan: &crate::ffi::MapPlan) -> Option<(Self, usize)> {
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
        let max_prefixlen = data_size * 8;
        let h = Self {
            magic: AtomicU32::new(MAGIC),
            root: AtomicU32::new(NIL),
            fresh: AtomicU32::new(0),
            n_entries: AtomicU64::new(0),
            ring_head: AtomicU64::new(0),
            ring_tail: AtomicU64::new(0),
            value_size,
            max_entries,
            data_size,
            max_prefixlen,
            pool_size,
            nodes_off,
            val_off,
            stride,
            ring_off,
        };
        Some((h, total))
    }
}
#[forbid(unsafe_code)]
fn bit(data: &[u8], index: usize) -> usize {
    data.get(index / 8)
        .map_or(0, |b| ((b >> (7 - index % 8)) & 1) as usize)
}
impl Header {
    pub(crate) unsafe fn prefix(&self, key: Key) -> Option<u32> {
        return_if!(key.is_null(), None);
        let mut n = 0u32;
        atomic_load_bytes(key, (&raw mut n).cast(), 4);
        (n <= self.max_prefixlen).then_some(n)
    }
    // Snapshot once so a changing caller cannot steer search and insertion
    // down different branches. Only the private buffer is borrowed.
    #[inline]
    unsafe fn key_data<'a>(&self, key: Key, buf: &'a mut [u8; MAX_DATA]) -> Option<&'a [u8]> {
        let data = buf.get_mut(..self.data_size as usize)?;
        atomic_load_bytes(key.add(4), data.as_mut_ptr(), data.len());
        Some(data)
    }
    /// # Safety
    /// A non-null base must cover the entire mapped trie for `'a`.
    pub(crate) unsafe fn at<'a>(base: Data) -> Option<View<'a, Self>> {
        View::<Self>::new(base).filter(|h| h.magic.load(Relaxed) == MAGIC)
    }
}
impl View<'_, Header> {
    fn node(&self, idx: u32) -> Option<Node<'_>> {
        return_if!(idx >= self.pool_size, None);
        let off = self.node_offset(idx);
        // SAFETY: each stride holds an aligned header followed by data_size atomic key bytes.
        unsafe {
            let data = self.slice(off + NODE_HDR_SIZE, self.data_size as usize);
            Some((idx, self.slice(off, 1).first()?, data))
        }
    }
    fn ring_slot(&self, position: u64) -> Option<&AtomicU32> {
        // SAFETY: layout reserves one aligned FIFO entry per pool node.
        let ring = unsafe { self.slice(self.ring_off, self.pool_size as usize) };
        ring.get(position.checked_rem(self.pool_size as u64)? as usize)
    }
}
#[inline(always)]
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
#[forbid(unsafe_code)]
impl View<'_, Header> {
    fn node_offset(&self, idx: u32) -> usize {
        self.nodes_off + idx as usize * self.stride
    }
    fn data(&self, idx: u32) -> Data {
        self.offset(self.node_offset(idx) + NODE_HDR_SIZE)
    }
    fn value(&self, idx: u32) -> Data {
        self.offset(self.node_offset(idx) + self.val_off)
    }
    /// Fresh nodes first, then the FIFO ring. Under the writer lock, one
    /// counter moves per step; a dead writer leaks at most its handed node.
    fn alloc(&self) -> Option<u32> {
        let fresh = self.fresh.load(Relaxed);
        if fresh < self.pool_size {
            self.fresh.store(fresh + 1, Relaxed);
            return Some(fresh);
        }
        let head = self.ring_head.load(Relaxed);
        return_if!(head == self.ring_tail.load(Relaxed), None);
        let idx = self.ring_slot(head)?.load(Relaxed);
        self.ring_head.store(head + 1, Relaxed);
        // Move head before rewriting; readers checking it discard this walk.
        fence(Release);
        Some(idx)
    }
    /// Queue an already-unlinked node in the FIFO ring.
    fn free(&self, idx: u32) {
        let tail = self.ring_tail.load(Relaxed);
        if let Some(slot) = self.ring_slot(tail) {
            slot.store(idx, Relaxed);
            self.ring_tail.store(tail + 1, Release);
        }
    }
    fn new_node(&self, prefix: u32, flags: u32) -> Option<(u32, &NodeHdr)> {
        let (idx, n, _) = self.node(self.alloc()?)?;
        for child in &n.child {
            child.store(NIL, Relaxed);
        }
        n.prefixlen.store(prefix, Relaxed);
        n.flags.store(flags, Relaxed);
        Some((idx, n))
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
        let mut slot = &self.root;
        let mut parent = None;
        let mut node = self.node(slot.load(Relaxed));
        let mut matched = 0;
        while let Some((idx, n, data)) = node {
            let plen = n.prefixlen.load(Relaxed);
            matched = prefix_match(data, key, plen.min(prefix));
            if matched != plen as usize || plen == prefix {
                break;
            }
            parent = Some((slot, idx, n));
            slot = n.child(bit(key, matched));
            node = self.node(slot.load(Relaxed));
        }
        Path {
            slot,
            node,
            matched,
            parent,
        }
    }
}
impl View<'_, Header> {
    pub(crate) unsafe fn lookup(&self, key: Key, key_prefix: u32, err_out: *mut i32) -> Data {
        let mut buf;
        let mut ipv4 = [0; 4];
        let key = if self.data_size == 4 {
            atomic_load_bytes(key.add(4), ipv4.as_mut_ptr(), 4);
            &ipv4[..]
        } else {
            buf = [0; MAX_DATA];
            some_or_return!(self.key_data(key, &mut buf), fail(err_out, -EINVAL))
        };
        let result = self.walk(|(idx, n, data), found| {
            let plen = n.prefixlen.load(Acquire);
            let matched = prefix_match(data, key, plen.min(key_prefix));
            return_if!(matched < plen as usize, NIL);
            if n.flags.load(Acquire) & FLAG_IM == 0 {
                *found = idx;
            }
            return_if!(matched >= key_prefix as usize, NIL);
            n.child(bit(key, matched)).load(Acquire)
        });
        if result == Err(-EBUSY) {
            crate::shm::lock::skipped();
        }
        result.map_or_else(|err| fail(err_out, err), |idx| self.value(idx))
    }

    pub(crate) unsafe fn first_key(&self, out: Data) -> i32 {
        self.walk(|(idx, n, data), found| {
            if n.flags.load(Acquire) & FLAG_IM != 0 {
                let left = n.child[0].load(Acquire);
                return_if!(left != NIL, left);
                return n.child[1].load(Acquire);
            }
            *found = idx;
            let prefix = n.prefixlen.load(Acquire);
            atomic_store_bytes(out, (&raw const prefix).cast(), 4);
            copy_bytes(out.add(4), data.as_ptr().cast(), data.len());
            NIL
        })
        .map_or_else(|err| err as i32, |_| 0)
    }

    /// Insert or update under the writer lock.
    pub(crate) unsafe fn update(&self, key: Key, value: Key, flags: u64) -> i64 {
        let key_prefix = some_or_return!(self.prefix(key), -EINVAL);
        return_if!(value.is_null() || flags > BPF_EXIST, -EINVAL);
        let mut buf = [0; MAX_DATA];
        let key = some_or_return!(self.key_data(key, &mut buf), -EINVAL);
        let path = self.search(key, key_prefix);
        let matched = path.matched;
        let full = || self.n_entries.load(Relaxed) >= self.max_entries as u64;
        let store = |idx| copy_bytes(self.value(idx), value, self.value_size as usize);
        let exact = |(_, n, _): &Node<'_>| n.prefixlen.load(Relaxed) as usize == matched;
        if let Some((idx, n, _)) = path.node.filter(exact) {
            let is_im = n.flags.load(Relaxed) & FLAG_IM != 0;
            return_if!(flags == BPF_NOEXIST && !is_im, -EEXIST);
            return_if!(flags == BPF_EXIST && is_im, -ENOENT);
            return_if!(is_im && full(), -ENOSPC);
            store(idx);
            if is_im {
                self.n_entries.fetch_add(1, Relaxed);
                n.flags.store(0, Release); // Publish the real node.
            }
            return 0;
        }
        return_if!(flags == BPF_EXIST, -ENOENT);
        return_if!(full(), -ENOSPC);
        let copy_key = |idx| atomic_store_bytes(self.data(idx), key.as_ptr(), key.len());
        let (leaf, node) = some_or_return!(self.new_node(key_prefix, 0), -ENOMEM);
        copy_key(leaf);
        store(leaf);
        let mut top = leaf;
        if let Some((idx, _, _)) = path.node {
            if matched == key_prefix as usize {
                // The new prefix covers idx. Read the next bit under the writer lock.
                let byte = atom8(self.data(idx).add(matched / 8)).load(Relaxed);
                node.child((byte >> (7 - matched % 8)) as usize)
                    .store(idx, Relaxed);
            } else {
                let Some((branch, split)) = self.new_node(matched as u32, FLAG_IM) else {
                    self.free(leaf);
                    return -ENOMEM;
                };
                top = branch;
                copy_key(top);
                let side = bit(key, matched);
                split.child(side).store(leaf, Relaxed);
                split.child(side ^ 1).store(idx, Relaxed);
            }
        }
        self.n_entries.fetch_add(1, Relaxed);
        path.slot.store(top, Release); // One release publishes the subtree.
        0
    }

    /// Remove under the writer lock.
    pub(crate) unsafe fn delete(&self, key: Key) -> i64 {
        let key_prefix = some_or_return!(self.prefix(key), -EINVAL);
        let mut buf = [0; MAX_DATA];
        let key = some_or_return!(self.key_data(key, &mut buf), -EINVAL);
        self.unlink(self.search(key, key_prefix), key_prefix)
    }
    #[forbid(unsafe_code)]
    fn unlink(&self, path: Path<'_>, key_prefix: u32) -> i64 {
        let (idx, n, _) = some_or_return!(path.node, -ENOENT);
        return_if!(
            n.prefixlen.load(Relaxed) != key_prefix
                || path.matched != key_prefix as usize
                || n.flags.load(Relaxed) & FLAG_IM != 0,
            -ENOENT
        );
        let [left, right] = n.child.each_ref().map(|c| c.load(Relaxed));
        if left != NIL && right != NIL {
            // Two children: keep the node intermediate and remove its value.
            n.flags.store(FLAG_IM, Release);
            self.n_entries.fetch_sub(1, Relaxed);
            return 0;
        }
        let child = left.min(right); // NIL sorts last.
        let parent = path
            .parent
            .filter(|&(_, _, n)| child == NIL && n.flags.load(Relaxed) & FLAG_IM != 0);
        if let Some((link, _, node)) = parent {
            let sibling = usize::from(node.child[0].load(Relaxed) == idx);
            link.store(node.child(sibling).load(Relaxed), Release);
        } else {
            path.slot.store(child, Release);
        }
        self.n_entries.fetch_sub(1, Relaxed);
        if let Some((_, p, _)) = parent {
            self.free(p);
        }
        self.free(idx);
        0
    }
}
#[cfg(test)]
pub(crate) unsafe fn entry_count(base: Data) -> u64 {
    Header::at(base).map_or(0, |h| h.n_entries.load(Relaxed))
}
