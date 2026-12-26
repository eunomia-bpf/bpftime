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
use crate::map::{Data, Key};
use crate::sys::{
    atomic_prefix, fail, Input, ShmSlice, View, EBUSY, EEXIST, EINVAL, ENOENT, ENOMEM, ENOSPC,
};
use crate::MapPlan;
use core::cell::Cell;
use core::sync::atomic::{Ordering::*, *};

const BPF_NOEXIST: u64 = 1; // linux/bpf.h update flags.
const BPF_EXIST: u64 = 2;

// Fixed nodes and a FIFO of retired indices share the trie allocation.
// Key bytes follow each node header. The inline value starts at val_off.
const MAX_DATA: usize = 256;
const TRIE_MAGIC: u32 = 0x4C50_4D31; // "LPM1".
const NIL: u32 = u32::MAX;
const FLAG_IM: u32 = 1; // Intermediate node: no value.
const LOOKUP_ATTEMPTS: u32 = 8;
record! { NodeHdr { child: [AtomicU32; 2], prefixlen: AtomicU32, flags: AtomicU32 } }
const _: () = assert!(size_of::<NodeHdr>() == 16);
impl NodeHdr {
    fn intermediate(&self) -> bool {
        self.flags.load(Acquire) & FLAG_IM != 0
    }
}
type Node<'a> = (u32, &'a NodeHdr, &'a [AtomicU8]);

// Geometry is immutable after initialization. Only writers touch the fresh
// cursor and FIFO slots. Readers use the atomic positions to detect reuse.
record! { Trie {
    magic: u32, root: AtomicU32, fresh: Cell<u32>, n_entries: AtomicU64,
    ring_head: AtomicU64, ring_tail: AtomicU64, value_size: u32, max_entries: u32,
    data_size: u32, max_prefixlen: u32, pool_size: u32, nodes_off: usize,
    val_off: usize, stride: usize, ring_off: usize,
}, Default }

impl Trie {
    #[inline(always)]
    fn layout(p: &MapPlan) -> Option<(Self, usize)> {
        // Mirrors map_init and the public LPM creation limits.
        let ok = (5..=4 + MAX_DATA as u32).contains(&p.key) && p.size != 0 && p.entries != 0;
        return_if!(!ok, None);
        let (pool, data) = (p.entries.checked_mul(2)?, p.key - 4);
        let value = (size_of::<NodeHdr>() + data as usize).next_multiple_of(8);
        let stride = (value + p.size as usize).next_multiple_of(8);
        let len = size_of::<Self>().checked_add((pool as usize).checked_mul(stride + 4)?)?;
        let mut h = Self::default();
        (h.magic, h.root, h.nodes_off) = (TRIE_MAGIC, NIL.into(), size_of::<Self>());
        (h.value_size, h.max_entries, h.pool_size) = (p.size, p.entries, pool);
        (h.data_size, h.max_prefixlen, h.val_off) = (data, data * 8, value);
        (h.stride, h.ring_off) = (stride, len - pool as usize * 4);
        Some((h, len))
    }
    #[inline(always)]
    fn valid(&self, p: &MapPlan) -> bool {
        let a = |t: &Self| (t.value_size, t.max_entries, t.pool_size, t.data_size);
        let b = |t: &Self| (t.max_prefixlen, t.nodes_off, t.val_off);
        let c = |t: &Self| (t.stride, t.ring_off);
        let ok = |(e, n)| p.bytes == n && a(self) == a(&e) && b(self) == b(&e) && c(self) == c(&e);
        self.magic == TRIE_MAGIC && Self::layout(p).is_some_and(ok)
    }
    /// As for the hash table, reserve returns private zeroed storage of the requested size.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn create(
        p: &MapPlan,
        reserve: impl FnOnce(usize) -> Result<Data, i32>,
    ) -> Result<(), i32> {
        let (hdr, len) = Self::layout(p).ok_or(crate::INVALID)?;
        unsafe { reserve(len)?.cast::<Self>().write(hdr) };
        Ok(())
    }
    /// # Safety
    /// The slab must contain a published trie for `'a`.
    #[allow(unsafe_code)]
    #[inline(always)]
    pub(crate) unsafe fn at<'a>(slab: &View<'a, crate::Slab>) -> Option<View<'a, Self>> {
        unsafe { slab.payload::<Self>() }.filter(|h| h.valid(&slab.plan))
    }
    // Snapshot live keys once, so search and publication use the same bits.
    #[inline(always)]
    fn decode<'a>(&self, input: Input, buf: &'a mut [u8]) -> Option<(&'a [u8], u32)> {
        let bytes = buf.get_mut(..self.data_size as usize + 4)?;
        input.read(0, bytes);
        let (prefix, data) = bytes.split_first_chunk::<4>()?;
        let n = u32::from_ne_bytes(*prefix);
        (n <= self.max_prefixlen).then_some((data, n))
    }
}

#[inline(always)]
fn bit(data: &[u8], i: usize) -> usize {
    data.get(i / 8)
        .map_or(0, |b| ((b >> (7 - i % 8)) & 1) as usize)
}

// Node publication uses the same atomic widths as the comparison.
impl View<'_, Trie> {
    #[allow(unsafe_code)]
    #[inline(always)]
    fn node(&self, idx: u32) -> Option<Node<'_>> {
        return_if!(idx >= self.pool_size, None);
        let off = self.nodes_off + idx as usize * self.stride;
        // SAFETY: each stride holds an aligned header followed by data_size atomic key bytes.
        let hdr = unsafe { self.slice(off, 1)? }.first()?;
        let data = unsafe { self.slice(off + size_of::<NodeHdr>(), self.data_size as usize)? };
        Some((idx, hdr, data))
    }
    #[allow(unsafe_code)]
    fn ring_slot(&self, position: u64) -> Option<&Cell<u32>> {
        // SAFETY: layout reserves one aligned FIFO entry per pool node.
        let ring = unsafe { self.slice(self.ring_off, self.pool_size as usize)? };
        ring.get(position.checked_rem(self.pool_size as u64)? as usize)
    }
    #[allow(unsafe_code)]
    fn value(&self, idx: u32) -> Option<ShmSlice<'_>> {
        let off = self.nodes_off + idx as usize * self.stride + self.val_off;
        // The inline value follows the atomic key, entirely within this node.
        unsafe { self.slice(off, self.value_size as usize) }.map(ShmSlice)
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
    #[inline(always)]
    fn walk(&self, mut visit: impl FnMut(Node<'_>, &mut u32) -> u32) -> Result<u32, i64> {
        for _ in 0..LOOKUP_ATTEMPTS {
            let tail = self.ring_tail.load(Acquire);
            let (mut idx, mut found) = (self.root.load(Acquire), NIL);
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

    fn longest(&self, input: Input, err: &mut i32) -> Data {
        let mut buf = [0; MAX_DATA + 4];
        let (key, prefix) = some_or_return!(self.decode(input, &mut buf), fail(err, -EINVAL));
        *err = 0;
        // For IPv4 the same big-endian word compares the prefix and selects
        // the next child. Wide keys retain the bounded atomic chunk walk.
        let ipv4 = <[u8; 4]>::try_from(key).map(u32::from_be_bytes);
        let result = self.walk(|(idx, n, data), found| {
            let plen = n.prefixlen.load(Acquire);
            return_if!(plen > prefix, NIL);
            let child = if let Ok(word) = ipv4 {
                let node = u32::from_be_bytes(ShmSlice(data).input().word().as_chunks::<4>().0[0]);
                return_if!((node ^ word).leading_zeros() < plen, NIL);
                (word.wrapping_shl(plen) >> 31) as usize
            } else {
                return_if!(atomic_prefix(data, key, plen) < plen as usize, NIL);
                bit(key, plen as usize)
            };
            if !n.intermediate() {
                *found = idx;
            }
            return_if!(plen == prefix, NIL);
            n.child[child].load(Acquire)
        });
        if result == Err(-EBUSY) {
            super::lock::skipped();
        }
        result
            .and_then(|i| self.value(i).ok_or(-EINVAL))
            .map_or_else(|rc| fail(err, rc), ShmSlice::ptr)
    }

    #[allow(unsafe_code)]
    pub(crate) unsafe fn lookup(&self, key: Key, err: &mut i32) -> Data {
        return_if!(key.is_null(), fail(err, -EINVAL));
        self.longest(unsafe { Input::new(key, self.data_size as usize + 4) }, err)
    }

    fn write_first(&self, out: ShmSlice<'_>) -> i32 {
        let mut buf = [0u8; MAX_DATA + 4];
        let dst = some_or_return!(buf.get_mut(..4 + self.data_size as usize), crate::INVALID);
        let (hdr, body) = some_or_return!(dst.split_first_chunk_mut::<4>(), crate::INVALID);
        status!(self.walk(|(idx, n, data), found| {
            if n.intermediate() {
                let left = n.child[0].load(Acquire);
                return_if!(left != NIL, left);
                return n.child[1].load(Acquire);
            }
            *found = idx;
            *hdr = n.prefixlen.load(Acquire).to_ne_bytes();
            ShmSlice(data).input().read(0, body);
            NIL
        }));
        out.store(dst);
        0
    }

    #[allow(unsafe_code)]
    pub(crate) unsafe fn first_key(&self, out: Data) -> i32 {
        return_if!(out.is_null(), crate::INVALID);
        self.write_first(unsafe { ShmSlice::new(out, 4 + self.data_size as usize) })
    }

    // Writers hold the trie lock. Keep the incoming link and its parent
    // during the single descent so deletion can promote a leaf's sibling.
    fn modify(&self, key: Input, update: Option<(Input, u64)>) -> i64 {
        return_if!(update.is_some_and(|(_, f)| f > BPF_EXIST), -EINVAL);
        let mut buf = [0; MAX_DATA + 4];
        let (key, kplen) = some_or_return!(self.decode(key, &mut buf), -EINVAL);
        let (mut link, mut parent) = (&self.root, None);
        let (node, at, hit) = loop {
            let Some(node @ (idx, n, data)) = self.node(link.load(Relaxed)) else {
                break (None, 0, None);
            };
            let plen = n.prefixlen.load(Relaxed);
            let at = atomic_prefix(data, key, plen.min(kplen));
            if at != plen as usize || plen == kplen {
                break (Some(node), at, (at == plen as usize).then_some((idx, n)));
            }
            let side = bit(key, at);
            parent = Some((link, idx, n, &n.child[side ^ 1]));
            link = &n.child[side];
        };
        let count = self.n_entries.load(Relaxed);
        if let Some((idx, n)) = hit.filter(|(_, n)| !n.intermediate()) {
            if let Some((value, flags)) = update {
                return_if!(flags == BPF_NOEXIST, -EEXIST);
                some_or_return!(self.value(idx), -EINVAL).copy(value);
                return 0;
            }
            let [left, right] = n.child.each_ref().map(|c| c.load(Relaxed));
            let (branching, child) = (left.max(right) != NIL, left.min(right)); // NIL sorts last.
            let parent = parent.filter(|(_, _, n, _)| child == NIL && n.intermediate());
            // Keep a branching prefix, or promote the remaining child or sibling.
            match parent {
                Some((incoming, _, _, sibling)) => incoming.store(sibling.load(Relaxed), Release),
                None if branching => n.flags.store(FLAG_IM, Release),
                None => link.store(child, Release),
            }
            // Restore capacity before a dying writer can publish either node for reuse.
            self.n_entries.store(count - 1, Release);
            let retired = [parent.map(|p| p.1), (!branching).then_some(idx)];
            for i in retired.into_iter().flatten() {
                self.free(i);
            }
            return 0;
        }
        let (value, _) = some_or_return!(update.filter(|&(_, f)| f != BPF_EXIST), -ENOENT);
        return_if!(count >= self.max_entries as u64, -ENOSPC);

        // Initialize both links once, before publishing the node.
        let build = |prefix, flags, children: [u32; 2]| {
            let (idx, n, data) = self.node(self.alloc()?)?;
            n.child[0].store(children[0], Relaxed);
            n.child[1].store(children[1], Relaxed);
            n.prefixlen.store(prefix, Relaxed);
            n.flags.store(flags, Relaxed);
            ShmSlice(data).store(key);
            Some(idx)
        };
        let (leaf, top) = if let Some((idx, n)) = hit {
            link = &n.flags; // Promote an intermediate node in place.
            (idx, 0)
        } else {
            let mut children = [NIL; 2];
            if let Some((idx, _, data)) = node.filter(|_| at == kplen as usize) {
                // The new prefix covers the old node.
                let b = some_or_return!(data.get(at / 8), -EINVAL).load(Relaxed);
                children[bit(&[b], at % 8)] = idx;
            }
            let leaf = some_or_return!(build(kplen, 0, children), -ENOMEM);
            let mut top = leaf;
            if let Some((idx, _, _)) = node.filter(|_| at < kplen as usize) {
                let mut links = [idx; 2];
                links[bit(key, at)] = leaf;
                top = some_or_return!(build(at as u32, FLAG_IM, links), {
                    self.free(leaf);
                    -ENOMEM
                });
            }
            (leaf, top)
        };
        some_or_return!(self.value(leaf), -EINVAL).copy(value);

        // The caller serializes writers. Count before publishing so an
        // interrupted insertion can only overcount, never exceed capacity.
        self.n_entries.store(count + 1, Relaxed);
        link.store(top, Release);
        0
    }

    #[allow(unsafe_code)]
    pub(crate) unsafe fn change(&self, key: Key, value: Key, update: Option<u64>) -> i64 {
        let bad = key.is_null() || update.is_some() && value.is_null();
        return_if!(bad, -EINVAL);
        let k = unsafe { Input::new(key, self.data_size as usize + 4) };
        let v = update.map(|f| (unsafe { Input::new(value, self.value_size as usize) }, f));
        self.modify(k, v)
    }
}

#[test]
fn valid_rejects_corrupt_trie_geometry() {
    let mut plan = MapPlan {
        key: 8,
        size: 16,
        entries: 4,
        ..Default::default()
    };
    let Some((mut h, len)) = Trie::layout(&plan) else {
        panic!("valid LPM trie plan must produce a layout");
    };
    plan.bytes = len;
    assert!(h.valid(&plan));
    h.data_size = MAX_DATA as u32 + 1;
    assert!(!h.valid(&plan));
    h.data_size = u32::MAX;
    assert!(!h.valid(&plan));
    h.data_size = 4;
    h.max_prefixlen = 64;
    assert!(!h.valid(&plan));
    h.max_prefixlen = 32;
    h.value_size = 32;
    assert!(!h.valid(&plan));
    h.value_size = 16;
    h.ring_off += 8;
    assert!(!h.valid(&plan));
    h.ring_off -= 8;
    plan.bytes -= 8;
    assert!(!h.valid(&plan));
}
