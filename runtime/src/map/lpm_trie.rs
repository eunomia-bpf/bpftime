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
use crate::sys::{
    align_up, atom8, atomic_load_bytes, atomic_prefix, atomic_store_bytes, fail, offset, EBUSY,
    EEXIST, EINVAL, ENOENT, ENOMEM, ENOSPC,
};
use core::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering::*};
const NIL: u32 = u32::MAX;
const FLAG_IM: u32 = 1; // Intermediate node: no value.
const LOOKUP_ATTEMPTS: u32 = 8;
const MAGIC: u32 = 0x4C50_4D31; // "LPM1".
const NODE_HDR_SIZE: usize = 16;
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
    fn child(&self, bit: usize) -> &AtomicU32 {
        &self.child[bit & 1]
    }
}

/// A writer may need the parent link to promote a leaf's sibling.
struct Path<'a> {
    slot: &'a AtomicU32,
    idx: u32,
    matched: usize,
    parent: Option<(&'a AtomicU32, u32)>,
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
const _: () = assert!(size_of::<NodeHdr>() == NODE_HDR_SIZE);
const _: () = assert!(NODE_HDR_SIZE.is_multiple_of(8));
#[forbid(unsafe_code)]
impl Header {
    /// Checked geometry and total size; malformed parameters return `None`.
    fn layout(key_size: u32, value_size: u32, max_entries: u32) -> Option<(Self, usize)> {
        // Mirrors map_init and the public LPM creation limits.
        return_if!(
            !(5..=260).contains(&key_size) || value_size == 0 || max_entries == 0,
            None
        );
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
    fn node_base(&self, idx: u32) -> *mut u8 {
        offset(self, self.nodes_off + idx as usize * self.stride)
    }
    fn data(&self, idx: u32) -> *mut u8 {
        self.node_base(idx).wrapping_add(NODE_HDR_SIZE)
    }
    fn value(&self, idx: u32) -> *mut u8 {
        self.node_base(idx).wrapping_add(self.val_off)
    }
}
impl Header {
    /// # Safety: `base` is null or a mapped `Header` region.
    pub(crate) unsafe fn at<'a>(base: *mut u8) -> Option<&'a Self> {
        base.cast::<Self>()
            .as_ref()
            .filter(|h| h.magic.load(Relaxed) == MAGIC)
    }
    unsafe fn hdr(&self, idx: u32) -> &NodeHdr {
        &*self.node_base(idx).cast()
    }
    /// FIFO slot for a monotonic counter; zero pool size has a safe fallback.
    unsafe fn ring_slot(&self, position: u64) -> &AtomicU32 {
        let index = position.checked_rem(self.pool_size as u64).unwrap_or(0);
        &*offset(self, self.ring_off)
            .cast::<AtomicU32>()
            .add(index as usize)
    }
    /// Big-endian bit `index`; out-of-range reads report zero like C++.
    unsafe fn bit(&self, data: *const u8, index: usize) -> usize {
        return_if!(index >= self.max_prefixlen as usize, 0);
        let byte = atom8(data.add(index / 8)).load(Relaxed);
        ((byte >> (7 - index % 8)) & 1) as usize
    }
    /// Compare the common prefix in big-endian bit order.
    unsafe fn prefix_match(&self, idx: u32, key: *const u8, bits: u32) -> usize {
        let limit = bits.min(self.max_prefixlen) as usize;
        atomic_prefix(self.data(idx), key.add(4), self.data_size as usize, limit)
    }

    /// Fresh nodes first, then the FIFO ring. Under the writer lock, one
    /// counter moves per step; a dead writer leaks at most its handed node.
    unsafe fn alloc(&self) -> u32 {
        let fresh = self.fresh.load(Relaxed);
        if fresh < self.pool_size {
            self.fresh.store(fresh + 1, Relaxed);
            return fresh;
        }
        let head = self.ring_head.load(Relaxed);
        return_if!(head == self.ring_tail.load(Relaxed), NIL);
        let idx = self.ring_slot(head).load(Relaxed);
        self.ring_head.store(head + 1, Relaxed);
        // Move head before rewriting; readers checking it discard this walk.
        fence(Release);
        idx
    }
    /// Queue an already-unlinked node in the FIFO ring.
    unsafe fn free(&self, idx: u32) {
        let tail = self.ring_tail.load(Relaxed);
        self.ring_slot(tail).store(idx, Relaxed);
        self.ring_tail.store(tail + 1, Release);
    }
    /// Build an unpublished node; null `value` creates a `FLAG_IM` node.
    unsafe fn new_node(&self, key: *const u8, prefixlen: u32, value: *const u8) -> u32 {
        let idx = self.alloc();
        return_if!(idx == NIL, NIL);
        let n = self.hdr(idx);
        for child in &n.child {
            child.store(NIL, Relaxed);
        }
        n.prefixlen.store(prefixlen, Relaxed);
        n.flags
            .store(if value.is_null() { FLAG_IM } else { 0 }, Relaxed);
        atomic_store_bytes(self.data(idx), key.add(4), self.data_size as usize);
        if !value.is_null() {
            atomic_store_bytes(self.value(idx), value, self.value_size as usize);
        }
        idx
    }
    // Both lock-free walks must finish reading (including any key copy)
    // before checking whether a node was recycled during the walk.
    #[forbid(unsafe_code)]
    fn walk(&self, visit: impl Fn(u32, &mut u32) -> u32) -> Result<u32, i64> {
        for _ in 0..LOOKUP_ATTEMPTS {
            let tail = self.ring_tail.load(Acquire);
            let mut idx = self.root.load(Acquire);
            let mut found = NIL;
            for _ in 0..=self.max_prefixlen {
                if idx >= self.pool_size {
                    break;
                }
                idx = visit(idx, &mut found);
            }
            fence(Acquire);
            if self.ring_head.load(Relaxed) <= tail {
                return (found != NIL).then_some(found).ok_or(-ENOENT);
            }
        }
        Err(-EBUSY)
    }

    pub(crate) unsafe fn lookup(
        &self,
        key: *const u8,
        key_prefix: u32,
        err_out: *mut i32,
    ) -> *mut u8 {
        let result = self.walk(|idx, found| {
            let n = self.hdr(idx);
            let plen = n.prefixlen.load(Acquire);
            let matched = self.prefix_match(idx, key, plen.min(key_prefix));
            return_if!(matched < plen as usize, NIL);
            if n.flags.load(Acquire) & FLAG_IM == 0 {
                *found = idx;
            }
            return_if!(matched >= key_prefix.min(self.max_prefixlen) as usize, NIL);
            n.child(self.bit(key.add(4), matched)).load(Acquire)
        });
        if result == Err(-EBUSY) {
            crate::shm::lock::skipped();
        }
        result.map_or_else(|err| fail(err_out, err), |idx| self.value(idx))
    }

    pub(crate) unsafe fn first_key(&self, out: *mut u8) -> i32 {
        self.walk(|idx, found| {
            let n = self.hdr(idx);
            if n.flags.load(Acquire) & FLAG_IM != 0 {
                let left = n.child[0].load(Acquire);
                return_if!(left != NIL, left);
                return n.child[1].load(Acquire);
            }
            *found = idx;
            out.cast::<u32>().write_unaligned(n.prefixlen.load(Acquire));
            atomic_load_bytes(self.data(idx), out.add(4), self.data_size as usize);
            NIL
        })
        .map_or_else(|err| err as i32, |_| 0)
    }

    // Writers hold the trie lock and supply a checked prefix.
    unsafe fn search(&self, key: *const u8, prefix: u32) -> Path<'_> {
        let mut slot = &self.root;
        let mut parent = None;
        let mut matched = 0;
        let mut idx;
        loop {
            idx = slot.load(Relaxed);
            if idx == NIL {
                break;
            }
            let n = self.hdr(idx);
            let plen = n.prefixlen.load(Relaxed);
            matched = self.prefix_match(idx, key, plen.min(prefix));
            if matched != plen as usize || plen == prefix {
                break;
            }
            parent = Some((slot, idx));
            slot = n.child(self.bit(key.add(4), matched));
        }
        Path {
            slot,
            idx,
            matched,
            parent,
        }
    }

    /// Insert or update under the writer lock.
    pub(crate) unsafe fn update(
        &self,
        key: *const u8,
        key_prefix: u32,
        value: *const u8,
        flags: u64,
    ) -> i64 {
        return_if!(value.is_null() || flags > BPF_EXIST, -EINVAL);
        let path = self.search(key, key_prefix);
        let idx = path.idx;
        let matched = path.matched;
        let full = || self.n_entries.load(Relaxed) >= self.max_entries as u64;
        if idx != NIL && self.hdr(idx).prefixlen.load(Relaxed) as usize == matched {
            let n = self.hdr(idx);
            let is_im = n.flags.load(Relaxed) & FLAG_IM != 0;
            return_if!(flags == BPF_NOEXIST && !is_im, -EEXIST);
            return_if!(flags == BPF_EXIST && is_im, -ENOENT);
            return_if!(is_im && full(), -ENOSPC);
            atomic_store_bytes(self.value(idx), value, self.value_size as usize);
            if is_im {
                self.n_entries.fetch_add(1, Relaxed);
                n.flags.store(0, Release); // Publish the real node.
            }
            return 0;
        }
        return_if!(flags == BPF_EXIST, -ENOENT);
        return_if!(full(), -ENOSPC);
        let leaf = self.new_node(key, key_prefix, value);
        return_if!(leaf == NIL, -ENOMEM);
        let mut top = leaf;
        if idx != NIL && matched == key_prefix as usize {
            // The new prefix covers idx: insert the leaf above it.
            let bit = self.bit(self.data(idx), matched);
            self.hdr(leaf).child(bit).store(idx, Relaxed);
        } else if idx != NIL {
            // Split at matched with a FLAG_IM node over leaf and idx.
            top = self.new_node(key, matched as u32, core::ptr::null());
            if top == NIL {
                self.free(leaf);
                return -ENOMEM;
            }
            let bit = self.bit(key.add(4), matched);
            let split = self.hdr(top);
            split.child(bit).store(leaf, Relaxed);
            split.child(bit ^ 1).store(idx, Relaxed);
        }
        self.n_entries.fetch_add(1, Relaxed);
        path.slot.store(top, Release); // One release publishes the subtree.
        0
    }

    /// Remove under the writer lock.
    pub(crate) unsafe fn delete(&self, key: *const u8, key_prefix: u32) -> i64 {
        let path = self.search(key, key_prefix);
        let idx = path.idx;
        return_if!(idx == NIL, -ENOENT);
        let n = self.hdr(idx);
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
            .filter(|&(_, p)| child == NIL && self.hdr(p).flags.load(Relaxed) & FLAG_IM != 0);
        if let Some((link, p)) = parent {
            let node = self.hdr(p);
            let sibling = usize::from(node.child[0].load(Relaxed) == idx);
            link.store(node.child(sibling).load(Relaxed), Release);
        } else {
            path.slot.store(child, Release);
        }
        self.n_entries.fetch_sub(1, Relaxed);
        if let Some((_, p)) = parent {
            self.free(p);
        }
        self.free(idx);
        0
    }
}
#[forbid(unsafe_code)]
pub(crate) fn checked_key(h: Option<&Header>, prefix: u32) -> Option<(&Header, u32)> {
    h.filter(|h| prefix <= h.max_prefixlen).map(|h| (h, prefix))
}
#[forbid(unsafe_code)]
pub(crate) fn required_bytes(k: u32, v: u32, n: u32) -> usize {
    Header::layout(k, v, n).map_or(0, |(_, len)| len)
}
#[forbid(unsafe_code)]
pub(crate) fn init((k, v, n): (u32, u32, u32), len: usize, install: impl FnOnce(Header)) -> i64 {
    let (h, _) = some_or_return!(
        Header::layout(k, v, n).filter(|(_, size)| *size <= len),
        -EINVAL
    );
    install(h);
    0
}
#[cfg(test)]
pub(crate) unsafe fn entry_count(base: *mut u8) -> u64 {
    Header::at(base).map_or(0, |h| h.n_entries.load(Relaxed))
}
