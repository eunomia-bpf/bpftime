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

use core::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicU8, Ordering};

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

unsafe fn node_base(h: &Header, idx: u32) -> *mut u8 {
	((h as *const Header).cast::<u8>() as *mut u8)
		.add(h.nodes_off)
		.add(idx as usize * h.stride)
}
unsafe fn node_hdr(h: &Header, idx: u32) -> &NodeHdr {
	&*node_base(h, idx).cast::<NodeHdr>()
}
unsafe fn node_data(h: &Header, idx: u32) -> *mut u8 {
	node_base(h, idx).add(NODE_HDR_SIZE)
}
unsafe fn node_value(h: &Header, idx: u32) -> *mut u8 {
	node_base(h, idx).add(h.val_off)
}

/// FIFO ring slot for a monotonic counter; the non-zero guard also removes the
/// divide-by-zero panic branch.
unsafe fn ring_slot(h: &Header, position: u64) -> &AtomicU32 {
	let pool = h.pool_size as u64;
	let index = if pool == 0 { 0 } else { (position % pool) as usize };
	&*(h as *const Header).cast::<u8>().add(h.ring_off).add(index * 4).cast::<AtomicU32>()
}

/// Big-endian bit `bit_index` of `data`; out-of-range reads report zero,
/// matching the C++ `extract_bit`.
unsafe fn extract_bit(data: *const u8, bit_index: usize, data_bits: usize) -> usize {
    if bit_index >= data_bits {
        return 0;
    }
    let byte = (*data.add(bit_index / 8).cast::<AtomicU8>()).load(Ordering::Relaxed);
    ((byte >> (7 - (bit_index % 8))) & 1) as usize
}

/// Child slot of node `idx` selected by big-endian bit `plen` of the key.
/// Only an extracted bit (0/1) indexes the array, so `get_unchecked` drops the
/// bounds-check panic branch without weakening the invariant.
unsafe fn child_at(h: &Header, idx: u32, key: *const u8, plen: u32) -> &AtomicU32 {
	node_hdr(h, idx)
		.child
		.get_unchecked(extract_bit(key.add(4), plen as usize, h.max_prefixlen as usize))
}

/// Relaxed atomic word-wise copy between local and shared memory, matching the
/// C++ stride order so a lock-free reader never mixes access widths with a
/// concurrent writer.
unsafe fn atomic_copy(dst: *mut u8, src: *const u8, len: usize, store: bool) {
    let mut off = 0;
    while off + 8 <= len {
        let p = dst.add(off).cast::<AtomicU64>();
        if store {
            (*p).store(src.add(off).cast::<u64>().read_unaligned(), Ordering::Relaxed);
        } else {
            dst.add(off).cast::<u64>().write_unaligned((*src.add(off).cast::<AtomicU64>()).load(Ordering::Relaxed));
        }
        off += 8;
    }
    if off + 4 <= len {
        let p = dst.add(off).cast::<AtomicU32>();
        if store {
            (*p).store(src.add(off).cast::<u32>().read_unaligned(), Ordering::Relaxed);
        } else {
            dst.add(off).cast::<u32>().write_unaligned((*src.add(off).cast::<AtomicU32>()).load(Ordering::Relaxed));
        }
        off += 4;
    }
    while off < len {
        if store {
            (*dst.add(off).cast::<AtomicU8>()).store(*src.add(off), Ordering::Relaxed);
        } else {
            dst.add(off)
                .write((*src.add(off).cast::<AtomicU8>()).load(Ordering::Relaxed));
        }
        off += 1;
    }
}

/// Bits shared between node `idx` and `key`, capped at
/// `min(prefixlen, key.prefixlen, max_prefixlen)`; the 64/32/8-bit word walks
/// with byte-swap and leading-zero counting mirror the C++ routine exactly.
unsafe fn prefix_match(h: &Header, idx: u32, prefixlen: u32, key: *const u8, key_prefix: u32) -> usize {
    let limit = prefixlen.min(key_prefix).min(h.max_prefixlen) as usize;
    if limit == 0 {
        return 0;
    }
    let (node_bits, key_bits) = (node_data(h, idx), key.add(4));
    let data_size = h.data_size as usize;
    let (mut off, mut matched) = (0usize, 0usize);
    // Compare one word and return the match length at the first differing
    // bit. `.to_be()` swaps on little-endian (no-op on big-endian), exactly
    // the __builtin_bswap conditional in the C++ code.
    while matched < limit && off + 8 <= data_size {
        let diff = ((*node_bits.add(off).cast::<AtomicU64>()).load(Ordering::Relaxed)
            ^ key_bits.add(off).cast::<u64>().read_unaligned())
        .to_be();
        if diff != 0 {
            return limit.min(matched + diff.leading_zeros() as usize);
        }
        off += 8;
        matched += 64;
    }
    if matched < limit && off + 4 <= data_size {
        let diff = ((*node_bits.add(off).cast::<AtomicU32>()).load(Ordering::Relaxed) as u64
            ^ key_bits.add(off).cast::<u32>().read_unaligned() as u64)
        .to_be();
        if diff != 0 {
            return limit.min(matched + diff.leading_zeros() as usize);
        }
        off += 4;
        matched += 32;
    }
    while matched < limit && off < data_size {
        let diff = (*node_bits.add(off).cast::<AtomicU8>()).load(Ordering::Relaxed)
            ^ key_bits.add(off).read();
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
unsafe fn alloc_node(h: &Header) -> u32 {
    let fresh = h.fresh.load(Ordering::Relaxed);
    if fresh < h.pool_size {
        h.fresh.store(fresh + 1, Ordering::Relaxed);
        return fresh;
    }
    let head = h.ring_head.load(Ordering::Relaxed);
    if head == h.ring_tail.load(Ordering::Relaxed) {
        return NIL;
    }
    let idx = ring_slot(h, head).load(Ordering::Relaxed);
    h.ring_head.store(head + 1, Ordering::Relaxed);
    // Order the head move before the rewrite: a lookup reading the new
    // contents also sees the moved head (see the retry check in lookup).
    fence(Ordering::Release);
    idx
}

/// Queue an already-unlinked node in the FIFO ring.
unsafe fn free_node(h: &Header, idx: u32) {
    let tail = h.ring_tail.load(Ordering::Relaxed);
    ring_slot(h, tail).store(idx, Ordering::Relaxed);
    h.ring_tail.store(tail + 1, Ordering::Release);
}

/// Build a fully initialized, not-yet-published node; `value == None` creates
/// an intermediate (`FLAG_IM`) node.
unsafe fn new_node(h: &Header, key: *const u8, prefixlen: u32, value: Option<*const u8>) -> u32 {
    let idx = alloc_node(h);
    if idx == NIL {
        return NIL;
    }
    let n = node_hdr(h, idx);
    // Only an extracted bit (0/1) indexes the array; skip bounds checks so no
    // panic branch is codegenned.
    n.child.get_unchecked(0).store(NIL, Ordering::Relaxed);
    n.child.get_unchecked(1).store(NIL, Ordering::Relaxed);
    n.prefixlen.store(prefixlen, Ordering::Relaxed);
    n.flags
        .store(if value.is_none() { FLAG_IM } else { 0 }, Ordering::Relaxed);
    atomic_copy(node_data(h, idx), key.add(4), h.data_size as usize, true);
    if let Some(p) = value {
        atomic_copy(node_value(h, idx), p, h.value_size as usize, true);
    }
    idx
}

/// Lock-free lookup with the FIFO-ring retry protocol.
unsafe fn lookup(h: &Header, key: *const u8, key_prefix: u32, err_out: *mut i32) -> *mut u8 {
    for _ in 0..LOOKUP_ATTEMPTS {
        let tail = h.ring_tail.load(Ordering::Acquire);
        let (mut found, mut idx) = (NIL, h.root.load(Ordering::Acquire));
        // Bounds and depth keep a walk through a recycled node finite; the
        // ring check below then discards its result.
        let mut depth = 0u32;
        while idx < h.pool_size && depth <= h.max_prefixlen {
            let n = node_hdr(h, idx);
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
            idx = child_at(h, idx, key, plen).load(Ordering::Acquire);
            depth += 1;
        }
        // Only nodes freed during the walk sit at ring positions >= tail;
        // none was rewritten unless allocation passed tail.
        fence(Ordering::Acquire);
        if h.ring_head.load(Ordering::Relaxed) > tail {
            continue;
        }
        if found == NIL {
            set_err(err_out, -(ENOENT as i32));
            return core::ptr::null_mut();
        }
        // The value is inline, so distinct keys never alias and a lookup
        // allocates nothing; the ring keeps it readable after delete until it
        // cycles.
        return node_value(h, found);
    }
    set_err(err_out, -(EBUSY as i32)); // Contended trylock skip.
    core::ptr::null_mut()
}

/// Insert or update one key; caller holds the writer lock.
unsafe fn update(h: &Header, key: *const u8, key_prefix: u32, value: *const u8, flags: u64) -> i64 {
    // `slot` addresses either `root` or a node's child field in the buffer.
    let mut slot: &AtomicU32 = &h.root;
    let mut idx;
    let mut matchlen = 0usize;
    loop {
        idx = slot.load(Ordering::Relaxed);
        if idx == NIL {
            break;
        }
        let n = node_hdr(h, idx);
        let plen = n.prefixlen.load(Ordering::Relaxed);
        matchlen = prefix_match(h, idx, plen, key, key_prefix);
        if plen as usize != matchlen || plen == key_prefix || plen == h.max_prefixlen {
            break;
        }
        slot = child_at(h, idx, key, plen);
    }

    // Same prefix: update in place; an intermediate node becomes real once its
    // value is written.
    if idx != NIL && node_hdr(h, idx).prefixlen.load(Ordering::Relaxed) as usize == matchlen {
        let n = node_hdr(h, idx);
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
        atomic_copy(node_value(h, idx), value, h.value_size as usize, true);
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
        let bit = extract_bit(node_data(h, idx), matchlen, h.max_prefixlen as usize);
        node_hdr(h, leaf).child.get_unchecked(bit).store(idx, Ordering::Relaxed);
    } else if idx != NIL {
        // Split at matchlen with an intermediate node over both.
        top = new_node(h, key, matchlen as u32, None);
        if top == NIL {
            free_node(h, leaf);
            return -ENOMEM;
        }
        let bit = extract_bit(key.add(4), matchlen, h.max_prefixlen as usize);
        node_hdr(h, top).child.get_unchecked(bit).store(leaf, Ordering::Relaxed);
        node_hdr(h, top)
            .child
            .get_unchecked(bit ^ 1)
            .store(idx, Ordering::Relaxed);
    }
    h.n_entries.fetch_add(1, Ordering::Relaxed);
    slot.store(top, Ordering::Release); // One-store publication of a complete subtree.
    0
}

/// Remove one key; caller holds the writer lock.
unsafe fn delete(h: &Header, key: *const u8, key_prefix: u32) -> i64 {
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
        let n = node_hdr(h, idx);
        let plen = n.prefixlen.load(Ordering::Relaxed);
        matchlen = prefix_match(h, idx, plen, key, key_prefix);
        if plen as usize != matchlen || plen == key_prefix {
            break;
        }
        parent = idx;
        trim2 = trim;
        trim = child_at(h, idx, key, plen);
    }
    if idx == NIL {
        return -ENOENT;
    }
    let n = node_hdr(h, idx);
    if n.prefixlen.load(Ordering::Relaxed) != key_prefix
        || matchlen != key_prefix as usize
        || n.flags.load(Ordering::Relaxed) & FLAG_IM != 0
    {
        return -ENOENT;
    }
    let child0 = n.child.get_unchecked(0).load(Ordering::Relaxed);
    let child1 = n.child.get_unchecked(1).load(Ordering::Relaxed);
    if child0 != NIL && child1 != NIL {
        n.flags.store(FLAG_IM, Ordering::Release); // Two children: turn intermediate.
        h.n_entries.fetch_sub(1, Ordering::Relaxed);
        return 0;
    }
    if parent != NIL
        && node_hdr(h, parent).flags.load(Ordering::Relaxed) & FLAG_IM != 0
        && child0 == NIL
        && child1 == NIL
    {
        // A leaf under an intermediate node: promote its sibling.
        let p = node_hdr(h, parent);
        let sibling_bit = if p.child.get_unchecked(0).load(Ordering::Relaxed) == idx {
            1
        } else {
            0
        };
        trim2.store(
            p.child.get_unchecked(sibling_bit).load(Ordering::Relaxed),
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
unsafe fn next_key(h: &Header, key: *const u8, next_key: *mut u8) -> i32 {
    if !key.is_null() || h.root.load(Ordering::Acquire) == NIL {
        return -(ENOENT as i32);
    }
    for _ in 0..LOOKUP_ATTEMPTS {
        let tail = h.ring_tail.load(Ordering::Acquire);
        let (mut found, mut idx) = (NIL, h.root.load(Ordering::Acquire));
        let mut depth = 0u32;
        while idx < h.pool_size && depth <= h.max_prefixlen {
            let n = node_hdr(h, idx);
            if n.flags.load(Ordering::Acquire) & FLAG_IM == 0 {
                found = idx;
                break;
            }
            let left = n.child.get_unchecked(0).load(Ordering::Acquire);
            idx = if left != NIL {
                left
            } else {
                n.child.get_unchecked(1).load(Ordering::Acquire)
            };
            depth += 1;
        }
        if found != NIL {
            next_key.cast::<u32>().write_unaligned(
                node_hdr(h, found).prefixlen.load(Ordering::Acquire),
            );
            atomic_copy(next_key.add(4), node_data(h, found), h.data_size as usize, false);
        }
        fence(Ordering::Acquire);
        if h.ring_head.load(Ordering::Relaxed) > tail {
            continue;
        }
        return if found == NIL { -(ENOENT as i32) } else { 0 };
    }
    -(EBUSY as i32)
}

// --- C ABI: raw pointers into the caller-owned flat buffer only. -----------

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
        Some((h, prefix)) => lookup(h, key, prefix, err_out),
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
        Some((h, prefix)) => update(h, key, prefix, value, flags),
        None => -EINVAL,
    }
}

/// Delete `key`; 0 on success or a negative errno.
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_delete(base: *mut u8, key: *const u8) -> i64 {
    match checked_key(base, key) {
        Some((h, prefix)) => delete(h, key, prefix),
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
    next_key(h, key, out_key)
}

/// Values currently stored (0 for a null or uninitialized buffer).
#[no_mangle]
pub unsafe extern "C" fn bpftime_runtime_rs_lpm_entry_count(base: *const u8) -> u64 {
    header(base as *mut u8).map_or(0, |h| h.n_entries.load(Ordering::Relaxed))
}
