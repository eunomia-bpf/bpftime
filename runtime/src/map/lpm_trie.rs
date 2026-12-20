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
//! - Writers are serialized by the robust recovering mutex on the C++ side.
//!   A writer that dies leaves the tree intact and leaks at most two nodes.
//!
//! All state is caller-owned; no heap, globals or allocation. Checked offsets
//! and indices keep every path panic-free.

use crate::shm::atomic::{align_up, atomic_load_bytes, atomic_store_bytes};
use core::sync::atomic::{fence, AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering};

// Linux UAPI errno values returned through the C ABI.
const EINVAL: i64 = 22;
const ENOENT: i64 = 2;
const EEXIST: i64 = 17;
const ENOMEM: i64 = 12;
const ENOSPC: i64 = 28;
const EBUSY: i64 = 16;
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
/// Control block at offset 0. Geometry is immutable after initialization;
/// the counters are atomic for lock-free readers.
#[repr(C)]
struct Header {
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
const _: () = assert!(core::mem::size_of::<NodeHdr>() == NODE_HDR_SIZE);
const _: () = assert!(NODE_HDR_SIZE.is_multiple_of(8));

impl Header {
    /// Checked geometry and total size; malformed parameters return `None`.
    fn layout(key_size: u32, value_size: u32, max_entries: u32) -> Option<(Self, usize)> {
        // Mirrors map_init and the public LPM creation limits.
        if !(5..=260).contains(&key_size)
            || value_size == 0
            || max_entries == 0
            || max_entries > (u32::MAX - 1) / 2
        {
            return None; // 2 * max_entries fits u32 beside NIL.
        }
        let data_size = key_size.checked_sub(4)?;
        let pool_size = max_entries.checked_mul(2)?;
        let nodes_off = align_up(core::mem::size_of::<Header>(), 8)?;
        let val_off = align_up(NODE_HDR_SIZE + data_size as usize, 8)?;
        let stride = align_up(val_off + value_size as usize, 8)?;
        let ring_off = nodes_off.checked_add((pool_size as usize).checked_mul(stride)?)?;
        let total = ring_off.checked_add((pool_size as usize).checked_mul(4)?)?;
        let max_prefixlen = data_size.checked_mul(8)?;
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
    /// # Safety: `base` is null or a mapped `Header` region.
    unsafe fn at(base: *mut u8) -> Option<&'static Self> {
        if base.is_null() {
            return None;
        }
        let h = &*base.cast::<Self>();
        (h.magic.load(Ordering::Relaxed) == MAGIC).then_some(h)
    }
    unsafe fn base(&self) -> *mut u8 {
        (self as *const Self).cast::<u8>().cast_mut()
    }
    unsafe fn node_base(&self, idx: u32) -> *mut u8 {
        self.base()
            .add(self.nodes_off)
            .add(idx as usize * self.stride)
    }
    unsafe fn hdr(&self, idx: u32) -> &NodeHdr {
        &*self.node_base(idx).cast::<NodeHdr>()
    }
    unsafe fn data(&self, idx: u32) -> *mut u8 {
        self.node_base(idx).add(NODE_HDR_SIZE)
    }
    unsafe fn value(&self, idx: u32) -> *mut u8 {
        self.node_base(idx).add(self.val_off)
    }
    /// FIFO slot for a monotonic counter; zero pool size has a safe fallback.
    unsafe fn ring_slot(&self, position: u64) -> &AtomicU32 {
        let pool = self.pool_size as u64;
        let index = if pool == 0 { 0 } else { position % pool };
        &*self
            .base()
            .add(self.ring_off)
            .add(index as usize * 4)
            .cast::<AtomicU32>()
    }
    /// Big-endian bit `index`; out-of-range reads report zero like C++.
    unsafe fn bit(&self, data: *const u8, index: usize) -> usize {
        if index >= self.max_prefixlen as usize {
            return 0;
        }
        let byte = (*data.add(index / 8).cast::<AtomicU8>()).load(Ordering::Relaxed);
        ((byte >> (7 - index % 8)) & 1) as usize
    }
    /// Only extracted bits 0/1 reach `get_unchecked`, removing the bounds-check
    /// panic branch without weakening that invariant.
    unsafe fn child_at(&self, idx: u32, bit: usize) -> &AtomicU32 {
        self.hdr(idx).child.get_unchecked(bit)
    }
    unsafe fn child(&self, idx: u32, key: *const u8, plen: u32) -> &AtomicU32 {
        self.child_at(idx, self.bit(key.add(4), plen as usize))
    }
    /// Prefix bits shared by node and key, capped by all three prefix limits.
    /// Byte-swap and leading-zero behavior mirror the C++ first-difference comparison.
    unsafe fn prefix_match(
        &self,
        idx: u32,
        prefixlen: u32,
        key: *const u8,
        key_prefix: u32,
    ) -> usize {
        let limit = prefixlen.min(key_prefix).min(self.max_prefixlen) as usize;
        if limit == 0 {
            return 0;
        }
        let node_bits = self.data(idx);
        let key_bits = key.add(4);
        let data_size = self.data_size as usize;
        let (mut off, mut matched) = (0usize, 0usize);
        macro_rules! words {
            ($a:ty, $u:ty, $w:ty, $bits:expr, $bytes:expr, $lz_sub:expr, $loop:tt) => {
                $loop matched < limit && off + $bytes <= data_size {
                    let diff = ((*node_bits.add(off).cast::<$a>()).load(Ordering::Relaxed) as $w
                        ^ key_bits.add(off).cast::<$u>().read_unaligned() as $w).to_be();
                    if diff != 0 {
                        return limit.min(matched + diff.leading_zeros() as usize - $lz_sub);
                    }
                    off += $bytes;
                    matched += $bits;
                }
            };
        }
        words!(AtomicU64, u64, u64, 64, 8, 0, while);
        // Match the shared copier's 4/2-byte tail widths to avoid mixed-width atomics.
        words!(AtomicU32, u32, u64, 32, 4, 0, if);
        words!(AtomicU16, u16, u16, 16, 2, 0, if);
        words!(AtomicU8, u8, u8, 8, 1, 0, while);
        limit
    }

    /// Fresh nodes first, then the FIFO ring. Under the writer lock, one
    /// counter moves per step; a dead writer leaks at most its handed node.
    unsafe fn alloc(&self) -> u32 {
        let fresh = self.fresh.load(Ordering::Relaxed);
        if fresh < self.pool_size {
            self.fresh.store(fresh + 1, Ordering::Relaxed);
            return fresh;
        }
        let head = self.ring_head.load(Ordering::Relaxed);
        if head == self.ring_tail.load(Ordering::Relaxed) {
            return NIL;
        }
        let idx = self.ring_slot(head).load(Ordering::Relaxed);
        self.ring_head.store(head + 1, Ordering::Relaxed);
        // Move head before rewriting; readers checking it discard this walk.
        fence(Ordering::Release);
        idx
    }
    /// Queue an already-unlinked node in the FIFO ring.
    unsafe fn free(&self, idx: u32) {
        let tail = self.ring_tail.load(Ordering::Relaxed);
        self.ring_slot(tail).store(idx, Ordering::Relaxed);
        self.ring_tail.store(tail + 1, Ordering::Release);
    }
    /// Build an unpublished node; null `value` creates a `FLAG_IM` node.
    unsafe fn new_node(&self, key: *const u8, prefixlen: u32, value: *const u8) -> u32 {
        let idx = self.alloc();
        if idx == NIL {
            return NIL;
        }
        let n = self.hdr(idx);
        n.child.get_unchecked(0).store(NIL, Ordering::Relaxed);
        n.child.get_unchecked(1).store(NIL, Ordering::Relaxed);
        n.prefixlen.store(prefixlen, Ordering::Relaxed);
        n.flags
            .store(if value.is_null() { FLAG_IM } else { 0 }, Ordering::Relaxed);
        atomic_store_bytes(self.data(idx), key.add(4), self.data_size as usize);
        if !value.is_null() {
            atomic_store_bytes(self.value(idx), value, self.value_size as usize);
        }
        idx
    }
    /// A walk is stale when allocation advanced past its FIFO ring snapshot.
    unsafe fn recycled(&self, tail: u64) -> bool {
        fence(Ordering::Acquire);
        self.ring_head.load(Ordering::Relaxed) > tail
    }

    /// Lock-free longest-prefix lookup with bounded depth and 8 retries.
    unsafe fn lookup(&self, key: *const u8, key_prefix: u32, err_out: *mut i32) -> *mut u8 {
        for _ in 0..LOOKUP_ATTEMPTS {
            let tail = self.ring_tail.load(Ordering::Acquire);
            let (mut found, mut idx) = (NIL, self.root.load(Ordering::Acquire));
            let mut depth = 0u32;
            while idx < self.pool_size && depth <= self.max_prefixlen {
                let n = self.hdr(idx);
                let plen = n.prefixlen.load(Ordering::Acquire);
                let matchlen = self.prefix_match(idx, plen, key, key_prefix);
                if matchlen < plen as usize {
                    break;
                }
                if n.flags.load(Ordering::Acquire) & FLAG_IM == 0 {
                    found = idx;
                }
                if matchlen == self.max_prefixlen as usize || matchlen >= key_prefix as usize {
                    break;
                }
                idx = self.child(idx, key, plen).load(Ordering::Acquire);
                depth += 1;
            }
            if self.recycled(tail) {
                continue;
            }
            if found == NIL {
                set_err(err_out, -ENOENT);
                return core::ptr::null_mut();
            }
            // The FIFO ring keeps the inline value readable after deletion.
            return self.value(found);
        }
        set_err(err_out, -EBUSY); // Contended trylock skip.
        core::ptr::null_mut()
    }

    /// First-key iteration follows the leftmost child to the first real node.
    unsafe fn first_key(&self, out: *mut u8) -> i32 {
        for _ in 0..LOOKUP_ATTEMPTS {
            let tail = self.ring_tail.load(Ordering::Acquire);
            let (mut found, mut idx) = (NIL, self.root.load(Ordering::Acquire));
            let mut depth = 0u32;
            while idx < self.pool_size && depth <= self.max_prefixlen {
                let n = self.hdr(idx);
                if n.flags.load(Ordering::Acquire) & FLAG_IM == 0 {
                    found = idx;
                    break;
                }
                let left = self.child_at(idx, 0).load(Ordering::Acquire);
                idx = if left != NIL {
                    left
                } else {
                    self.child_at(idx, 1).load(Ordering::Acquire)
                };
                depth += 1;
            }
            if found != NIL {
                // Copy before the generation check; a stale walk retries it.
                out.cast::<u32>()
                    .write_unaligned(self.hdr(found).prefixlen.load(Ordering::Acquire));
                atomic_load_bytes(self.data(found), out.add(4), self.data_size as usize);
            }
            if self.recycled(tail) {
                continue;
            }
            return if found == NIL { -(ENOENT as i32) } else { 0 };
        }
        -(EBUSY as i32)
    }
    /// Insert or update one key; the C++ writer lock serializes callers.
    unsafe fn update(&self, key: *const u8, key_prefix: u32, value: *const u8, flags: u64) -> i64 {
        // `slot` addresses either root or a child field in the flat buffer.
        let mut slot = &self.root;
        let mut idx;
        let mut matchlen = 0usize;
        loop {
            idx = slot.load(Ordering::Relaxed);
            if idx == NIL {
                break;
            }
            let n = self.hdr(idx);
            let plen = n.prefixlen.load(Ordering::Relaxed);
            matchlen = self.prefix_match(idx, plen, key, key_prefix);
            if plen as usize != matchlen || plen == key_prefix || plen == self.max_prefixlen {
                break;
            }
            slot = self.child(idx, key, plen);
        }
        if idx != NIL && self.hdr(idx).prefixlen.load(Ordering::Relaxed) as usize == matchlen {
            let n = self.hdr(idx);
            let is_im = n.flags.load(Ordering::Relaxed) & FLAG_IM != 0;
            if flags == BPF_NOEXIST && !is_im {
                return -EEXIST;
            }
            if flags == BPF_EXIST && is_im {
                return -ENOENT;
            }
            if is_im && self.n_entries.load(Ordering::Relaxed) >= self.max_entries as u64 {
                return -ENOSPC;
            }
            atomic_store_bytes(self.value(idx), value, self.value_size as usize);
            if is_im {
                self.n_entries.fetch_add(1, Ordering::Relaxed);
                n.flags.store(0, Ordering::Release); // Publish the real node.
            }
            return 0;
        }
        if flags == BPF_EXIST {
            return -ENOENT;
        }
        if self.n_entries.load(Ordering::Relaxed) >= self.max_entries as u64 {
            return -ENOSPC;
        }
        let leaf = self.new_node(key, key_prefix, value);
        if leaf == NIL {
            return -ENOMEM;
        }
        let mut top = leaf;
        if idx != NIL && matchlen == key_prefix as usize {
            // The new prefix covers idx: insert the leaf above it.
            let bit = self.bit(self.data(idx), matchlen);
            self.hdr(leaf)
                .child
                .get_unchecked(bit)
                .store(idx, Ordering::Relaxed);
        } else if idx != NIL {
            // Split at matchlen with a FLAG_IM node over leaf and idx.
            top = self.new_node(key, matchlen as u32, core::ptr::null());
            if top == NIL {
                self.free(leaf);
                return -ENOMEM;
            }
            let bit = self.bit(key.add(4), matchlen);
            let top_n = self.hdr(top);
            top_n
                .child
                .get_unchecked(bit)
                .store(leaf, Ordering::Relaxed);
            top_n
                .child
                .get_unchecked(bit ^ 1)
                .store(idx, Ordering::Relaxed);
        }
        self.n_entries.fetch_add(1, Ordering::Relaxed);
        slot.store(top, Ordering::Release); // One release publishes the subtree.
        0
    }

    /// Remove one key; the C++ writer lock serializes callers.
    unsafe fn delete(&self, key: *const u8, key_prefix: u32) -> i64 {
        let mut trim = &self.root;
        let mut trim2 = trim;
        let mut parent = NIL;
        let mut idx;
        let mut matchlen = 0usize;
        loop {
            idx = trim.load(Ordering::Relaxed);
            if idx == NIL {
                break;
            }
            let n = self.hdr(idx);
            let plen = n.prefixlen.load(Ordering::Relaxed);
            matchlen = self.prefix_match(idx, plen, key, key_prefix);
            if plen as usize != matchlen || plen == key_prefix {
                break;
            }
            parent = idx;
            trim2 = trim;
            trim = self.child(idx, key, plen);
        }
        if idx == NIL {
            return -ENOENT;
        }
        let n = self.hdr(idx);
        if n.prefixlen.load(Ordering::Relaxed) != key_prefix
            || matchlen != key_prefix as usize
            || n.flags.load(Ordering::Relaxed) & FLAG_IM != 0
        {
            return -ENOENT;
        }
        let child0 = n.child.get_unchecked(0).load(Ordering::Relaxed);
        let child1 = n.child.get_unchecked(1).load(Ordering::Relaxed);
        if child0 != NIL && child1 != NIL {
            // Two children: keep the node intermediate and remove its value.
            n.flags.store(FLAG_IM, Ordering::Release);
            self.n_entries.fetch_sub(1, Ordering::Relaxed);
            return 0;
        }
        let p = if parent != NIL { self.hdr(parent) } else { n };
        if parent != NIL
            && p.flags.load(Ordering::Relaxed) & FLAG_IM != 0
            && child0 == NIL
            && child1 == NIL
        {
            // Leaf under an intermediate parent: promote its sibling.
            let sibling_bit = if p.child.get_unchecked(0).load(Ordering::Relaxed) == idx {
                1
            } else {
                0
            };
            trim2.store(
                p.child.get_unchecked(sibling_bit).load(Ordering::Relaxed),
                Ordering::Release,
            );
            self.n_entries.fetch_sub(1, Ordering::Relaxed);
            self.free(parent);
            self.free(idx);
            return 0;
        }
        trim.store(
            if child0 != NIL { child0 } else { child1 },
            Ordering::Release,
        );
        self.n_entries.fetch_sub(1, Ordering::Relaxed);
        self.free(idx);
        0
    }
}

unsafe fn set_err(err_out: *mut i32, value: i64) {
    if !err_out.is_null() {
        err_out.write(value as i32);
    }
}
/// Validate an initialized buffer and its map-sized LPM key.
unsafe fn checked_key(base: *mut u8, key: *const u8) -> Option<(&'static Header, u32)> {
    let h = Header::at(base)?;
    if key.is_null() {
        return None;
    }
    let prefix = key.cast::<u32>().read_unaligned();
    (prefix <= h.max_prefixlen).then_some((h, prefix))
}

/// Buffer size required for the parameters, or 0 if invalid.
pub(crate) fn bpftime_runtime_rs_lpm_required_bytes(
    key_size: u32,
    value_size: u32,
    max_entries: u32,
) -> usize {
    Header::layout(key_size, value_size, max_entries).map_or(0, |(_, total)| total)
}

/// Initialize an empty trie; 0 on success and `-EINVAL` for invalid geometry,
/// a null base or an undersized buffer. The caller maps the requested region.
pub(crate) unsafe fn bpftime_runtime_rs_lpm_init(
    base: *mut u8,
    buffer_len: usize,
    key_size: u32,
    value_size: u32,
    max_entries: u32,
) -> i64 {
    let Some((h, total)) = Header::layout(key_size, value_size, max_entries) else {
        return -EINVAL;
    };
    if base.is_null() || buffer_len < total {
        return -EINVAL;
    }
    base.cast::<Header>().write(h);
    0
}
/// Value pointer for `key`, or NULL with `-ENOENT`, `-EINVAL` or `-EBUSY`.
pub(crate) unsafe fn bpftime_runtime_rs_lpm_lookup(
    base: *mut u8,
    key: *const u8,
    err_out: *mut i32,
) -> *mut u8 {
    let Some((h, prefix)) = checked_key(base, key) else {
        set_err(err_out, -EINVAL);
        return core::ptr::null_mut();
    };
    h.lookup(key, prefix, err_out)
}

/// Insert or update `key` with `value`; writes are serialized by the caller.
pub(crate) unsafe fn bpftime_runtime_rs_lpm_update(
    base: *mut u8,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    if value.is_null() || flags > BPF_EXIST {
        return -EINVAL;
    }
    let Some((h, prefix)) = checked_key(base, key) else {
        return -EINVAL;
    };
    h.update(key, prefix, value, flags)
}

/// Delete `key`; 0 on success or a negative errno.
pub(crate) unsafe fn bpftime_runtime_rs_lpm_delete(base: *mut u8, key: *const u8) -> i64 {
    let Some((h, prefix)) = checked_key(base, key) else {
        return -EINVAL;
    };
    h.delete(key, prefix)
}

/// First leftmost real key into `out_key`; a non-null `key` yields `-ENOENT`.
pub(crate) unsafe fn bpftime_runtime_rs_lpm_next_key(
    base: *mut u8,
    key: *const u8,
    out_key: *mut u8,
) -> i32 {
    let Some(h) = Header::at(base) else {
        return -(EINVAL as i32);
    };
    if out_key.is_null() {
        return -(EINVAL as i32);
    }
    if !key.is_null() || h.root.load(Ordering::Acquire) == NIL {
        return -(ENOENT as i32);
    }
    h.first_key(out_key)
}

/// Values currently stored (0 for a null or uninitialized buffer).
pub(crate) unsafe fn bpftime_runtime_rs_lpm_entry_count(base: *const u8) -> u64 {
    Header::at(base.cast_mut()).map_or(0, |h| h.n_entries.load(Ordering::Relaxed))
}
