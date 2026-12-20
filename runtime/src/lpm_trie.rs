/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Lock-free longest-prefix-match trie over one flat preallocated byte
//! buffer in shared memory: a `no_std` port of the kernel-style `lpm_trie`
//! (`kernel/bpf/lpm_trie.c`) with a pool of `2 * max_entries` fixed nodes
//! linked by `u32` indices; every intermediate node holds two children.
//!
//! Concurrency model, identical to the previous C++ implementation:
//! - Lookups take no lock. A writer publishes a built node, or unlinks one,
//!   with a single release store, so a concurrent reader always walks a
//!   well-formed tree.
//! - Freed nodes queue in a FIFO ring and recycle only after every node freed
//!   before them. A lookup snapshots the ring position first; if allocation
//!   advanced past it, a freed node may have been rewritten, so the lookup
//!   retries and returns `-EBUSY` after a few attempts (a trylock skip).
//! - Writers are serialized by the robust recovering mutex held on the C++
//!   side. A writer that dies at any step leaves the tree intact and leaks at
//!   most the two nodes it was linking or freeing.
//!
//! All state lives in the caller-owned flat buffer; no heap, no globals, no
//! allocation, and every index/offset is checked so no path can panic.

use core::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};

// Linux UAPI errno values returned through the C ABI.
const EINVAL: i64 = 22;
const ENOENT: i64 = 2;
const EEXIST: i64 = 17;
const ENOMEM: i64 = 12;
const ENOSPC: i64 = 28;
const EBUSY: i64 = 16;
const NIL: u32 = u32::MAX; // Missing node marker, matching the kernel.
const FLAG_IM: u32 = 1; // Node is intermediate and carries no value.
const LOOKUP_ATTEMPTS: u32 = 8; // Retries before giving up like a trylock.
const MAGIC: u32 = 0x4C50_4D31; // Initialization stamp ("LPM1").
const NODE_HDR_SIZE: usize = 16; // `repr(C)` NodeHdr size, asserted below.

const BPF_NOEXIST: u64 = 1; // BPF map update flags (linux/bpf.h).
const BPF_EXIST: u64 = 2;

/// Fixed node header; the key payload follows and the inline value follows at
/// [`Header::val_off`].
#[repr(C)]
struct NodeHdr {
    child: [AtomicU32; 2],
    prefixlen: AtomicU32,
    flags: AtomicU32,
}

/// Control block at offset 0 of the flat buffer. Geometry is immutable after
/// initialization; the counters use atomics for the lock-free readers.
#[repr(C)]
pub struct Header {
    magic: AtomicU32,
    root: AtomicU32,
    fresh: AtomicU32, // Never-used nodes first, then freed ones via the ring.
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

/// Validated geometry plus the total flat-buffer size. Every multiplication
/// is checked, so malformed parameters fail instead of overflowing.
struct Geometry {
    data_size: u32,
    max_prefixlen: u32,
    pool_size: u32,
    nodes_off: usize,
    val_off: usize,
    stride: usize,
    ring_off: usize,
    total: usize,
}

fn geometry(key_size: u32, value_size: u32, max_entries: u32) -> Option<Geometry> {
    // Mirrors bpf_map_handler::map_init and the public LPM creation limits.
    if !(5..=260).contains(&key_size) || value_size == 0 || max_entries == 0
        || max_entries > (u32::MAX - 1) / 2
    {
        return None; // 2 * max_entries must fit in u32 beside the NIL marker.
    }
    let data_size = key_size.checked_sub(4)?;
    let pool_size = max_entries.checked_mul(2)?;
    let nodes_off = (core::mem::size_of::<Header>() + 7) & !7;
    let val_off = (NODE_HDR_SIZE + data_size as usize + 7) & !7;
    let stride = (val_off + value_size as usize + 7) & !7;
    let ring_off = nodes_off.checked_add((pool_size as usize).checked_mul(stride)?)?;
    let total = ring_off.checked_add(pool_size as usize * 4)?;
    Some(Geometry {
        data_size,
        max_prefixlen: data_size.checked_mul(8)?,
        pool_size,
        nodes_off,
        val_off,
        stride,
        ring_off,
        total,
    })
}

/// Initialized header behind `base`, or `None` for a null/uninitialized one.
///
/// # Safety
/// `base` is null or points at a mapped `size_of::<Header>()` byte region.
unsafe fn header(base: *mut u8) -> Option<&'static Header> {
    if base.is_null() {
        return None;
    }
    let h = &*base.cast::<Header>();
    (h.magic.load(Ordering::Relaxed) == MAGIC).then_some(h)
}

unsafe fn set_err(err_out: *mut i32, value: i32) {
    if !err_out.is_null() {
        err_out.write(value);
    }
}

#[forbid(unsafe_code)]
mod core_safe {
use super::*;
use crate::shm_atomic::{ShmView, ShmStrided};
pub(super) struct Trie<'a> {
    pub(super) h: &'a Header,
    pub(super) nodes: ShmStrided<'a, NodeHdr>,
    pub(super) ring: &'a [AtomicU32],
    pub(super) data: ShmView,
    pub(super) words64: &'a [AtomicU64],
    pub(super) words32: &'a [AtomicU32],
}
impl core::ops::Deref for Trie<'_> {
    type Target = Header;
    fn deref(&self) -> &Header { self.h }
}
macro_rules! node {
    ($h:expr, $i:expr, $error:expr) => {
        match $h.nodes.get($i as usize) { Some(n) => n, None => return $error }
    };
}
#[inline(always)]
fn node_data(h: &Trie, idx: u32) -> Option<ShmView> {
    h.data.subview(h.nodes_off.wrapping_add((idx as usize).wrapping_mul(h.stride)).wrapping_add(NODE_HDR_SIZE), h.data_size as usize)
}
#[inline(always)]
fn node_value(h: &Trie, idx: u32) -> Option<ShmView> {
    h.data.subview(h.nodes_off.wrapping_add((idx as usize).wrapping_mul(h.stride)).wrapping_add(h.val_off), h.value_size as usize)
}
fn ring_slot<'a>(h: &'a Trie, position: u64) -> Option<&'a AtomicU32> {
    h.ring.get(position.checked_rem(h.pool_size as u64)? as usize)
}
fn extract_bit(data: &[u8], bit: usize, bits: usize) -> usize {
    if bit >= bits { return 0; }
    ((data.get(bit / 8).copied().unwrap_or(0) >> (7 - bit % 8)) & 1) as usize
}
fn child(n: &NodeHdr, bit: usize) -> &AtomicU32 {
    if bit & 1 == 0 { &n.child[0] } else { &n.child[1] }
}
#[inline(always)]
fn child_at<'a>(h: &'a Trie, idx: u32, key: &[u8], plen: u32) -> Option<&'a AtomicU32> {
    Some(child(h.nodes.get(idx as usize)?, extract_bit(key.get(4..).unwrap_or(&[]), plen as usize, h.max_prefixlen as usize)))
}
#[inline(always)]
fn local_word(bytes: &[u8], off: usize, size: usize) -> u64 {
    let mut word = [0; 8];
    for (d, s) in word.iter_mut().take(size).zip(bytes.get(off..).unwrap_or(&[])) { *d = *s; }
    u64::from_ne_bytes(word)
}
#[inline(always)]
fn shared_word(data: &ShmView, off: usize, size: usize) -> u64 {
    let mut word = [0; 8];
    if let Some(dst) = word.get_mut(..size) { data.read_bytes(off, dst); }
    u64::from_ne_bytes(word)
}
// Read the same complete atomic word used by the writer, then select its bit.
fn node_bit(h: &Trie, idx: u32, bit: usize) -> usize {
    if bit >= h.max_prefixlen as usize { return 0; }
    let Some(data) = node_data(h, idx) else { return 0; };
    let byte = bit / 8;
    let size = h.data_size as usize;
    let (off, width) = if byte < size / 8 * 8 { (byte / 8 * 8, 8) }
        else if byte < size / 8 * 8 + (size % 8 / 4 * 4) { (size / 8 * 8, 4) }
        else { (byte, 1) };
    let bytes = shared_word(&data, off, width).to_ne_bytes();
    ((bytes.get(byte - off).copied().unwrap_or(0) >> (7 - bit % 8)) & 1) as usize
}

/// Bits shared between node `idx` and `key`, capped at
/// `min(prefixlen, key.prefixlen, max_prefixlen)`; the 64/32/8-bit word walks
/// with byte-swap and leading-zero counting mirror the C++ routine exactly.
#[inline(always)]
fn prefix_match(h: &Trie, idx: u32, prefixlen: u32, key: &[u8], key_prefix: u32) -> usize {
    let limit = prefixlen.min(key_prefix).min(h.max_prefixlen) as usize;
    if limit == 0 {
        return 0;
    }
    let node_off = (idx as usize).wrapping_mul(h.stride).wrapping_add(NODE_HDR_SIZE);
    let key_bits = key.get(4..).unwrap_or(&[]);
    let data_size = h.data_size as usize;
    let (mut off, mut matched) = (0usize, 0usize);
    // Compare one word and return the match length at the first differing
    // bit. `.to_be()` swaps on little-endian (no-op on big-endian), exactly
    // the __builtin_bswap conditional in the C++ code.
    for chunk in key_bits.chunks_exact(8) {
        if matched >= limit { return limit; }
        let diff = (h.words64.get((node_off + off) / 8).map_or(0, |w| w.load(Ordering::Relaxed))
            ^ local_word(chunk, 0, 8))
        .to_be();
        if diff != 0 {
            return limit.min(matched + diff.leading_zeros() as usize);
        }
        off += 8;
        matched += 64;
    }
    if matched < limit && off + 4 <= data_size {
        let diff = (h.words32.get((node_off + off) / 4).map_or(0, |w| w.load(Ordering::Relaxed)) as u64
            ^ local_word(key_bits, off, 4))
        .to_be();
        if diff != 0 {
            return limit.min(matched + diff.leading_zeros() as usize);
        }
        off += 4;
        matched += 32;
    }
    while matched < limit && off < data_size {
        let Some(node_bits) = node_data(h, idx) else { return 0; };
        let diff = shared_word(&node_bits, off, 1) as u8
            ^ local_word(key_bits, off, 1) as u8;
        if diff != 0 {
            // The u8 is promoted to u32: its top 24 bits are zero.
            return limit.min(matched + ((diff as u32).leading_zeros() - 24) as usize);
        }
        off += 1;
        matched += 8;
    }
    limit
}

/// Allocate a node: fresh nodes first, then the FIFO ring. Runs under the
/// writer lock; one counter moves per step, so a dead writer leaks at most the
/// node it was handed.
fn alloc_node(h: &Trie) -> u32 {
    let fresh = h.fresh.load(Ordering::Relaxed);
    if fresh < h.pool_size {
        h.fresh.store(fresh + 1, Ordering::Relaxed);
        return fresh;
    }
    let head = h.ring_head.load(Ordering::Relaxed);
    if head == h.ring_tail.load(Ordering::Relaxed) {
        return NIL;
    }
    let idx = match ring_slot(h, head) { Some(w) => w.load(Ordering::Relaxed), None => return NIL };
    h.ring_head.store(head + 1, Ordering::Relaxed);
    // Order the head move before the rewrite: a lookup reading the new
    // contents also sees the moved head (see the retry check in lookup).
    fence(Ordering::Release);
    idx
}

/// Queue an already-unlinked node in the FIFO ring.
fn free_node(h: &Trie, idx: u32) {
    let tail = h.ring_tail.load(Ordering::Relaxed);
    if let Some(w) = ring_slot(h, tail) { w.store(idx, Ordering::Relaxed); }
    h.ring_tail.store(tail + 1, Ordering::Release);
}

/// Build a fully initialized, not-yet-published node; `value == None` creates
/// an intermediate (`FLAG_IM`) node.
fn new_node(h: &Trie, key: &[u8], prefixlen: u32, value: Option<&[u8]>) -> u32 {
    let idx = alloc_node(h);
    if idx == NIL {
        return NIL;
    }
    let n = node!(h, idx, NIL);
    // Only an extracted bit (0/1) indexes the array; skip bounds checks so no
    // panic branch is codegenned.
    n.child[0].store(NIL, Ordering::Relaxed);
    n.child[1].store(NIL, Ordering::Relaxed);
    n.prefixlen.store(prefixlen, Ordering::Relaxed);
    n.flags
        .store(if value.is_none() { FLAG_IM } else { 0 }, Ordering::Relaxed);
    if let Some(data) = node_data(h, idx) { data.write_stride_bytes(0, key.get(4..).unwrap_or(&[])); }
    if let Some(p) = value {
        if let Some(data) = node_value(h, idx) { data.write_stride_bytes(0, p); }
    }
    idx
}

/// Lock-free lookup with the FIFO-ring retry protocol.
pub(super) fn lookup(h: &Trie, key: &[u8], key_prefix: u32) -> Result<*mut u8, i32> {
    for _ in 0..LOOKUP_ATTEMPTS {
        let tail = h.ring_tail.load(Ordering::Acquire);
        let (mut found, mut idx) = (NIL, h.root.load(Ordering::Acquire));
        // Bounds and depth keep a walk through a recycled node finite; the
        // ring check below then discards its result.
        let mut depth = 0u32;
        while idx < h.pool_size && depth <= h.max_prefixlen {
            let n = node!(h, idx, Err(-(EINVAL as i32)));
            let plen = n.prefixlen.load(Ordering::Acquire);
            let matchlen = prefix_match(h, idx, plen, key, key_prefix);
            if matchlen < plen as usize {
                break;
            }
            if n.flags.load(Ordering::Acquire) & FLAG_IM == 0 {
                found = idx;
            }
            if matchlen == h.max_prefixlen as usize || matchlen >= key_prefix as usize {
                break;
            }
            idx = match child_at(h, idx, key, plen) { Some(w) => w, None => return Err(-(EINVAL as i32)) }.load(Ordering::Acquire);
            depth += 1;
        }
        // Only nodes freed during the walk sit at ring positions >= tail;
        // none was rewritten unless allocation passed tail.
        fence(Ordering::Acquire);
        if h.ring_head.load(Ordering::Relaxed) > tail {
            continue;
        }
        if found == NIL {
            return Err(-(ENOENT as i32));
        }
        // The value is inline, so distinct keys never alias and a lookup
        // allocates nothing; the ring keeps it readable after delete until it
        // cycles.
        return node_value(h, found).and_then(|v| v.ptr(0, 0)).ok_or(-(EINVAL as i32));
    }
    Err(-(EBUSY as i32)) // Contended trylock skip.
}

/// Insert or update one key; caller holds the writer lock.
pub(super) fn update(h: &Trie, key: &[u8], key_prefix: u32, value: &[u8], flags: u64) -> i64 {
    // `slot` addresses either `root` or a node's child field in the buffer.
    let mut slot: &AtomicU32 = &h.root;
    let mut idx;
    let mut matchlen = 0usize;
    loop {
        idx = slot.load(Ordering::Relaxed);
        if idx == NIL {
            break;
        }
        let n = node!(h, idx, -EINVAL);
        let plen = n.prefixlen.load(Ordering::Relaxed);
        matchlen = prefix_match(h, idx, plen, key, key_prefix);
        if plen as usize != matchlen || plen == key_prefix || plen == h.max_prefixlen {
            break;
        }
        slot = match child_at(h, idx, key, plen) { Some(w) => w, None => return -EINVAL };
    }

    // Same prefix: update in place; an intermediate node becomes real once its
    // value is written.
    if idx != NIL && node!(h, idx, -EINVAL).prefixlen.load(Ordering::Relaxed) as usize == matchlen {
        let n = node!(h, idx, -EINVAL);
        let is_im = n.flags.load(Ordering::Relaxed) & FLAG_IM != 0;
        if flags == BPF_NOEXIST && !is_im {
            return -EEXIST;
        }
        if flags == BPF_EXIST && is_im {
            return -ENOENT;
        }
        if is_im && h.n_entries.load(Ordering::Relaxed) >= h.max_entries as u64 {
            return -ENOSPC;
        }
        if let Some(data) = node_value(h, idx) { data.write_stride_bytes(0, value); }
        if is_im {
            h.n_entries.fetch_add(1, Ordering::Relaxed);
            n.flags.store(0, Ordering::Release);
        }
        return 0;
    }
    if flags == BPF_EXIST || h.n_entries.load(Ordering::Relaxed) >= h.max_entries as u64 {
        return if flags == BPF_EXIST { -ENOENT } else { -ENOSPC };
    }
    let leaf = new_node(h, key, key_prefix, Some(value));
    if leaf == NIL {
        return -ENOMEM;
    }
    let mut top = leaf;
    if idx != NIL && matchlen == key_prefix as usize {
        // The new prefix covers idx: insert the leaf as idx's parent.
        let bit = node_bit(h, idx, matchlen);
        child(node!(h, leaf, -EINVAL), bit).store(idx, Ordering::Relaxed);
    } else if idx != NIL {
        // Split at matchlen with an intermediate node over both.
        top = new_node(h, key, matchlen as u32, None);
        if top == NIL {
            free_node(h, leaf);
            return -ENOMEM;
        }
        let bit = extract_bit(key.get(4..).unwrap_or(&[]), matchlen, h.max_prefixlen as usize);
        child(node!(h, top, -EINVAL), bit).store(leaf, Ordering::Relaxed);
        child(node!(h, top, -EINVAL), bit ^ 1)
            .store(idx, Ordering::Relaxed);
    }
    h.n_entries.fetch_add(1, Ordering::Relaxed);
    slot.store(top, Ordering::Release); // One-store publication of a complete subtree.
    0
}

/// Remove one key; caller holds the writer lock.
pub(super) fn delete(h: &Trie, key: &[u8], key_prefix: u32) -> i64 {
    let mut trim: &AtomicU32 = &h.root;
    let mut trim2 = trim;
    let mut parent = NIL;
    let mut idx;
    let mut matchlen = 0usize;
    loop {
        idx = trim.load(Ordering::Relaxed);
        if idx == NIL {
            break;
        }
        let n = node!(h, idx, -EINVAL);
        let plen = n.prefixlen.load(Ordering::Relaxed);
        matchlen = prefix_match(h, idx, plen, key, key_prefix);
        if plen as usize != matchlen || plen == key_prefix {
            break;
        }
        parent = idx;
        trim2 = trim;
        trim = match child_at(h, idx, key, plen) { Some(w) => w, None => return -EINVAL };
    }
    if idx == NIL {
        return -ENOENT;
    }
    let n = node!(h, idx, -EINVAL);
    if n.prefixlen.load(Ordering::Relaxed) != key_prefix
        || matchlen != key_prefix as usize
        || n.flags.load(Ordering::Relaxed) & FLAG_IM != 0
    {
        return -ENOENT;
    }
    let child0 = n.child[0].load(Ordering::Relaxed);
    let child1 = n.child[1].load(Ordering::Relaxed);
    if child0 != NIL && child1 != NIL {
        n.flags.store(FLAG_IM, Ordering::Release); // Two children: turn intermediate.
        h.n_entries.fetch_sub(1, Ordering::Relaxed);
        return 0;
    }
    if parent != NIL
        && node!(h, parent, -EINVAL).flags.load(Ordering::Relaxed) & FLAG_IM != 0
        && child0 == NIL
        && child1 == NIL
    {
        // A leaf under an intermediate node: promote its sibling.
        let p = node!(h, parent, -EINVAL);
        let sibling_bit = if p.child[0].load(Ordering::Relaxed) == idx {
            1
        } else {
            0
        };
        trim2.store(
            child(p, sibling_bit).load(Ordering::Relaxed),
            Ordering::Release,
        );
        h.n_entries.fetch_sub(1, Ordering::Relaxed);
        free_node(h, parent);
        free_node(h, idx);
        return 0;
    }
    trim.store(if child0 != NIL { child0 } else { child1 }, Ordering::Release);
    h.n_entries.fetch_sub(1, Ordering::Relaxed);
    free_node(h, idx);
    0
}

/// First-key-only iteration: the leftmost real node's key.
pub(super) fn next_key(h: &Trie, has_key: bool, next_key: &mut [u8]) -> i32 {
    if has_key || h.root.load(Ordering::Acquire) == NIL {
        return -(ENOENT as i32);
    }
    for _ in 0..LOOKUP_ATTEMPTS {
        let tail = h.ring_tail.load(Ordering::Acquire);
        let (mut found, mut idx) = (NIL, h.root.load(Ordering::Acquire));
        let mut depth = 0u32;
        while idx < h.pool_size && depth <= h.max_prefixlen {
            let n = node!(h, idx, -(EINVAL as i32));
            if n.flags.load(Ordering::Acquire) & FLAG_IM == 0 {
                found = idx;
                break;
            }
            let left = n.child[0].load(Ordering::Acquire);
            idx = if left != NIL {
                left
            } else {
                n.child[1].load(Ordering::Acquire)
            };
            depth += 1;
        }
        if found != NIL {
            let prefix = node!(h, found, -(EINVAL as i32)).prefixlen.load(Ordering::Acquire).to_ne_bytes();
            for (d, s) in next_key.iter_mut().zip(prefix) { *d = s; }
            if let (Some(dst), Some(src)) = (next_key.get_mut(4..), node_data(h, found)) { src.read_bytes(0, dst); }
        }
        fence(Ordering::Acquire);
        if h.ring_head.load(Ordering::Relaxed) > tail {
            continue;
        }
        return if found == NIL { -(ENOENT as i32) } else { 0 };
    }
    -(EBUSY as i32)
}

}
use core_safe::*;

// --- C ABI: raw pointers into the caller-owned flat buffer only. -----------

impl Header {
    #[inline(always)]
    unsafe fn view(&self) -> Option<Trie<'_>> {
        use crate::shm_atomic::{ShmView, ShmStrided};
        let base = self as *const Self as *mut u8;
        Some(Trie {
            h: self,
            nodes: ShmStrided::from_validated(base.add(self.nodes_off), self.pool_size as usize, self.stride),
            ring: core::slice::from_raw_parts(base.add(self.ring_off).cast(), self.pool_size as usize),
            data: ShmView::from_validated(base, self.ring_off.wrapping_add(self.pool_size as usize * 4)),
            words64: core::slice::from_raw_parts(base.add(self.nodes_off).cast(), (self.ring_off - self.nodes_off) / 8),
            words32: core::slice::from_raw_parts(base.add(self.nodes_off).cast(), (self.ring_off - self.nodes_off) / 4),
        })
    }
}

/// Validate the initialized buffer and LPM key, returning the header and the
/// key's prefix length. A null key or an over-long prefix yields `None`.
unsafe fn checked_key(base: *mut u8, key: *const u8) -> Option<(&'static Header, u32)> {
    let h = header(base)?;
    if key.is_null() {
        return None;
    }
    let prefix = key.cast::<u32>().read_unaligned();
    (prefix <= h.max_prefixlen).then_some((h, prefix))
}

/// Buffer size required for the parameters, or 0 if invalid.
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_lpm_required_bytes(
    key_size: u32, value_size: u32, max_entries: u32,
) -> usize {
    geometry(key_size, value_size, max_entries).map_or(0, |g| g.total)
}

/// Initialize an empty trie; 0 on success, `-EINVAL` on invalid parameters or
/// an undersized buffer. `base..base + buffer_len` must be writable memory.
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_init(
    base: *mut u8, buffer_len: usize, key_size: u32, value_size: u32, max_entries: u32,
) -> i64 {
    let g = match geometry(key_size, value_size, max_entries) {
        Some(g) => g,
        None => return -EINVAL,
    };
    if base.is_null() || buffer_len < g.total {
        return -EINVAL;
    }
    base.cast::<Header>().write(Header {
        magic: AtomicU32::new(MAGIC),
        root: AtomicU32::new(NIL),
        fresh: AtomicU32::new(0),
        n_entries: AtomicU64::new(0),
        ring_head: AtomicU64::new(0),
        ring_tail: AtomicU64::new(0),
        value_size,
        max_entries,
        data_size: g.data_size,
        max_prefixlen: g.max_prefixlen,
        pool_size: g.pool_size,
        nodes_off: g.nodes_off,
        val_off: g.val_off,
        stride: g.stride,
        ring_off: g.ring_off,
    });
    0
}

/// Value pointer for `key`, or NULL with `*err_out` set to `-ENOENT`,
/// `-EINVAL`, or `-EBUSY`. `base` is initialized and `key` a map-sized key.
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_lookup(
    base: *mut u8, key: *const u8, err_out: *mut i32,
) -> *mut u8 {
    match checked_key(base, key) {
        Some((h, prefix)) => {
            let result = h.view().ok_or(-(EINVAL as i32)).and_then(|view|
                lookup(&view, core::slice::from_raw_parts(key, h.data_size as usize + 4), prefix));
            match result { Ok(p) => p, Err(rc) => { set_err(err_out, rc); core::ptr::null_mut() } }
        },
        None => {
            set_err(err_out, -(EINVAL as i32));
            core::ptr::null_mut()
        }
    }
}

/// Insert or update `key` with `value`; writes are serialized by the caller.
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_update(
    base: *mut u8, key: *const u8, value: *const u8, flags: u64,
) -> i64 {
    if value.is_null() || flags > BPF_EXIST {
        return -EINVAL;
    }
    match checked_key(base, key) {
        Some((h, prefix)) => h.view().map_or(-EINVAL, |view| update(&view,
            core::slice::from_raw_parts(key, h.data_size as usize + 4), prefix,
            core::slice::from_raw_parts(value, h.value_size as usize), flags)),
        None => -EINVAL,
    }
}

/// Delete `key`; 0 on success or a negative errno.
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_delete(base: *mut u8, key: *const u8) -> i64 {
    match checked_key(base, key) {
        Some((h, prefix)) => h.view().map_or(-EINVAL, |view| delete(&view,
            core::slice::from_raw_parts(key, h.data_size as usize + 4), prefix)),
        None => -EINVAL,
    }
}

/// First (leftmost real) key into `out_key`; a non-null `key` yields
/// `-ENOENT`, matching the previous behavior.
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_next_key(
    base: *mut u8, key: *const u8, out_key: *mut u8,
) -> i32 {
    // Iteration starts from a null key, so only the buffer and output
    // pointer are validated; the inner routine handles a null `key`.
    let Some(h) = header(base) else {
        return -(EINVAL as i32);
    };
    if out_key.is_null() {
        return -(EINVAL as i32);
    }
    h.view().map_or(-(EINVAL as i32), |view| next_key(&view, !key.is_null(), core::slice::from_raw_parts_mut(out_key, h.data_size as usize + 4)))
}

/// Values currently stored (0 for a null or uninitialized buffer).
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_entry_count(base: *const u8) -> u64 {
    header(base as *mut u8).map_or(0, |h| h.n_entries.load(Ordering::Relaxed))
}
