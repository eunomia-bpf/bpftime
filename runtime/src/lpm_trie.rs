//! Lock-free longest-prefix-match trie over a flat, preallocated shared-memory
//! byte buffer.
//!
//! This is a `no_std` Rust port of the kernel-style `lpm_trie_map`
//! (`kernel/bpf/lpm_trie.c`): a pool of `2 * max_entries` fixed nodes linked by
//! `u32` indices, every intermediate node holding two children so the pool
//! always contains the whole tree.
//!
//! Concurrency model, kept identical to the C++ original:
//! - Lookups take no lock. A writer publishes a fully built node, or unlinks
//!   one, with a single release store, so a concurrent reader always walks a
//!   well-formed tree.
//! - Freed nodes queue in a FIFO ring and are recycled only after every node
//!   freed before them. A lookup snapshots the ring's free position before the
//!   walk; if allocation advanced past it, a node freed during the walk may have
//!   been rewritten and the lookup retries, giving up with `-EBUSY` after a few
//!   attempts (the C++ wrapper accounts it as a trylock skip).
//! - Writes are serialized by the robust recovering mutex held on the C++
//!   side. A writer that dies at any step leaves the tree intact and leaks at
//!   most the two nodes it was linking or freeing.
//!
//! All state lives inside the caller-owned flat buffer; the crate holds no
//! global or heap state and performs no allocation.

use core::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicU8, Ordering};

use crate::shm_atomic::{align_up, atomic_load_bytes, atomic_store_bytes, checked_mul_add};

/// Missing node marker, matching the kernel and the C++ implementation.
const NIL: u32 = u32::MAX;
/// Node flag: the node is an intermediate one without a stored value.
const FLAG_IM: u32 = 1;
/// Lookup retries before giving up like a contended trylock.
const LOOKUP_ATTEMPTS: u32 = 8;
/// Sanity stamp written once at initialization.
const MAGIC: u32 = 0x4C50_4D31; // "LPM1"
/// Size of [`NodeHdr`]; `repr(C)` keeps it at 16 bytes (asserted below).
const NODE_HDR_SIZE: usize = 16;

// Linux uapi errno values returned through the C ABI; the C++ side negates the
// same `<cerrno>` constants.
const EINVAL: i64 = 22;
const ENOENT: i64 = 2;
const ENOMEM: i64 = 12;
const EEXIST: i64 = 17;
const ENOSPC: i64 = 28;
const EBUSY: i64 = 16;

// BPF map update flags (linux/bpf.h): BPF_ANY is 0 (the default, validated
// as flags <= BPF_EXIST rather than named).
const BPF_NOEXIST: u64 = 1;
const BPF_EXIST: u64 = 2;

/// Fixed node header. The key payload starts immediately after it and the
/// inline value follows at [`LpmTrieHeader::val_off`].
#[repr(C)]
struct NodeHdr {
    child: [AtomicU32; 2],
    prefixlen: AtomicU32,
    flags: AtomicU32,
}

/// Control block placed at offset 0 of the flat buffer. Geometry fields are
/// immutable after initialization; the rest use atomics for lock-free readers
/// and the mutex-serialized writer.
#[repr(C)]
pub struct LpmTrieHeader {
    magic: AtomicU32,
    root: AtomicU32,
    /// Never-used nodes are handed out first, then freed ones via the ring.
    fresh: AtomicU32,
    _pad0: u32,
    n_entries: AtomicU64,
    ring_head: AtomicU64,
    ring_tail: AtomicU64,
    key_size: u32,
    value_size: u32,
    max_entries: u32,
    data_size: u32,
    max_prefixlen: u32,
    pool_size: u32,
    _pad1: u32,
    nodes_off: usize,
    val_off: usize,
    stride: usize,
    ring_off: usize,
    buffer_len: usize,
}

const _: () = assert!(core::mem::size_of::<NodeHdr>() == NODE_HDR_SIZE);
const _: () = assert!(NODE_HDR_SIZE.is_multiple_of(8));

/// Validated geometry plus the total buffer size required.
struct Geometry {
    key_size: u32,
    value_size: u32,
    max_entries: u32,
    data_size: u32,
    max_prefixlen: u32,
    pool_size: u32,
    nodes_off: usize,
    val_off: usize,
    stride: usize,
    ring_off: usize,
    total: usize,
}

/// Validate the creation parameters and compute the flat layout. Every
/// multiplication and addition is checked, so malformed parameters fail with
/// `None` instead of overflowing.
fn geometry(key_size: u32, value_size: u32, max_entries: u32) -> Option<Geometry> {
    // Mirrors bpf_map_handler::map_init and the public LPM_* limits.
    if !(5..=260).contains(&key_size) || value_size == 0 || max_entries == 0 {
        return None;
    }
    // (u32::MAX - 1) / 2 keeps 2 * max_entries inside u32 with room for NIL.
    if max_entries > (u32::MAX - 1) / 2 {
        return None;
    }
    let data_size = key_size.checked_sub(4)?;
    let max_prefixlen = (data_size as usize).checked_mul(8)? as u32;
    let pool_size = (max_entries as usize)
        .checked_mul(2)?
        .try_into()
        .ok()?;

    let nodes_off = align_up(core::mem::size_of::<LpmTrieHeader>(), 8)?;
    let val_off = align_up(NODE_HDR_SIZE.checked_add(data_size as usize)?, 8)?;
    let stride = align_up(val_off.checked_add(value_size as usize)?, 8)?;
    let ring_off = checked_mul_add(pool_size as usize, stride, nodes_off)?;
    let total = checked_mul_add(pool_size as usize, 4, ring_off)?;

    Some(Geometry {
        key_size,
        value_size,
        max_entries,
        data_size,
        max_prefixlen,
        pool_size,
        nodes_off,
        val_off,
        stride,
        ring_off,
        total,
    })
}

/// Return the validated header behind `base`, or `None` for a null or
/// uninitialized buffer.
///
/// # Safety
/// `base` must be null or point to a buffer at least
/// `size_of::<LpmTrieHeader>()` bytes long.
unsafe fn header<'a>(base: *mut u8) -> Option<&'a LpmTrieHeader> {
    if base.is_null() {
        return None;
    }
    let h = &*base.cast::<LpmTrieHeader>();
    if h.magic.load(Ordering::Relaxed) != MAGIC {
        None
    } else {
        Some(h)
    }
}

unsafe fn set_err(err_out: *mut i32, value: i32) {
    if !err_out.is_null() {
        err_out.write(value);
    }
}

unsafe fn base_of(h: &LpmTrieHeader) -> *mut u8 {
    (h as *const LpmTrieHeader).cast::<u8>() as *mut u8
}

/// # Safety
/// `idx` must be below `h.pool_size`.
unsafe fn node_base(h: &LpmTrieHeader, idx: u32) -> *mut u8 {
    base_of(h)
        .add(h.nodes_off)
        .add((idx as usize).wrapping_mul(h.stride))
}

unsafe fn node_hdr<'a>(h: &LpmTrieHeader, idx: u32) -> &'a NodeHdr {
    &*node_base(h, idx).cast::<NodeHdr>()
}

unsafe fn node_data(h: &LpmTrieHeader, idx: u32) -> *mut u8 {
    node_base(h, idx).add(NODE_HDR_SIZE)
}

unsafe fn node_value(h: &LpmTrieHeader, idx: u32) -> *mut u8 {
    node_base(h, idx).add(h.val_off)
}

/// FIFO ring slot for monotonic counter `position`. The explicit non-zero
/// guard both defends a corrupted header and hands LLVM the fact it needs to
/// lower the modulus to a raw `urem` without a divide-by-zero panic branch.
unsafe fn ring_index_of(h: &LpmTrieHeader, position: u64) -> usize {
    let pool_size = h.pool_size as u64;
    if pool_size == 0 {
        0
    } else {
        (position % pool_size) as usize
    }
}

/// Address of ring slot `ring_index` (`ring_index < pool_size`).
unsafe fn ring_slot(h: &LpmTrieHeader, ring_index: usize) -> *mut AtomicU32 {
    base_of(h)
        .add(h.ring_off)
        .add(ring_index.wrapping_mul(4))
        .cast::<AtomicU32>()
}

/// Read the `bpf_lpm_trie_key.prefixlen` field (unaligned, caller-local key).
unsafe fn key_prefixlen(key: *const u8) -> u32 {
    key.cast::<u32>().read_unaligned()
}

/// Pointer to the `bpf_lpm_trie_key.data` flexible array.
unsafe fn key_data(key: *const u8) -> *const u8 {
    key.add(4)
}

/// Child slot selector without an index panic: `bit` is always 0 or 1.
unsafe fn child_slot(n: &NodeHdr, bit: usize) -> &AtomicU32 {
    // Callers only pass an extracted bit (0 or 1); skip the bounds-checked
    // index so no panic branch is codegenned.
    unsafe { n.child.get_unchecked(bit) }
}

/// Big-endian bit `bit_index` of `data`; out-of-range reads report zero,
/// matching the C++ `extract_bit`.
unsafe fn extract_bit(data: *const u8, bit_index: usize, data_bits: usize) -> usize {
    if bit_index >= data_bits {
        return 0;
    }
    let byte = (*data.add(bit_index / 8).cast::<core::sync::atomic::AtomicU8>())
        .load(Ordering::Relaxed);
    ((byte >> (7 - (bit_index % 8))) & 1) as usize
}

/// Count the bits shared between node `idx` and `key`, capped at
/// `min(prefixlen, key.prefixlen, max_prefixlen)`. Word-wise 64/32/8-bit
/// strides with byte-swap and leading-zero counting mirror the C++ routine,
/// including its behavior on every key width and bit boundary.
unsafe fn longest_prefix_match(
    h: &LpmTrieHeader,
    idx: u32,
    prefixlen: u32,
    key: *const u8,
    key_prefix: u32,
) -> usize {
    let limit = prefixlen.min(key_prefix).min(h.max_prefixlen) as usize;
    if limit == 0 {
        return 0;
    }
    let node_bits = node_data(h, idx);
    let key_bits = key_data(key);
    let data_size = h.data_size as usize;
    let mut off = 0usize;
    let mut matched = 0usize;

    while matched < limit && off + 8 <= data_size {
        let a = (*node_bits.add(off).cast::<AtomicU64>()).load(Ordering::Relaxed);
        let b = key_bits.add(off).cast::<u64>().read_unaligned();
        // `.to_be()` swaps on little-endian and is a no-op on big-endian,
        // exactly the __builtin_bswap64 conditional in the C++ code.
        let diff = (a ^ b).to_be();
        if diff != 0 {
            return limit.min(matched + diff.leading_zeros() as usize);
        }
        off += 8;
        matched += 64;
    }
    if matched < limit && off + 4 <= data_size {
        let a = (*node_bits.add(off).cast::<AtomicU32>()).load(Ordering::Relaxed);
        let b = key_bits.add(off).cast::<u32>().read_unaligned();
        let diff = (a ^ b).to_be();
        if diff != 0 {
            return limit.min(matched + diff.leading_zeros() as usize);
        }
        off += 4;
        matched += 32;
    }
    while matched < limit && off < data_size {
        let a = (*node_bits.add(off).cast::<AtomicU8>()).load(Ordering::Relaxed);
        let b = key_bits.add(off).read();
        let diff = a ^ b;
        if diff != 0 {
            // The u8 is promoted to u32: its top 24 bits are zero.
            let lz = (diff as u32).leading_zeros() - 24;
            return limit.min(matched + lz as usize);
        }
        off += 1;
        matched += 8;
    }
    limit
}

/// Allocate a node: fresh nodes first, then the FIFO free ring. Runs under the
/// writer lock. Each step moves one counter with one store, so a dead writer
/// leaks at most the node it was handed.
unsafe fn alloc_node(h: &LpmTrieHeader) -> u32 {
    let fresh = h.fresh.load(Ordering::Relaxed);
    if fresh < h.pool_size {
        h.fresh.store(fresh.wrapping_add(1), Ordering::Relaxed);
        return fresh;
    }
    let head = h.ring_head.load(Ordering::Relaxed);
    if head == h.ring_tail.load(Ordering::Relaxed) {
        return NIL;
    }
    let ring_index = ring_index_of(h, head);
    let idx = (*ring_slot(h, ring_index)).load(Ordering::Relaxed);
    h.ring_head.store(head.wrapping_add(1), Ordering::Relaxed);
    // Order the head move before the node rewrite: a lookup that reads the new
    // contents also sees the moved head (see the retry check in lookup).
    fence(Ordering::Release);
    idx
}

/// Queue an already-unlinked node in the FIFO ring.
unsafe fn free_node(h: &LpmTrieHeader, idx: u32) {
    let tail = h.ring_tail.load(Ordering::Relaxed);
    let ring_index = ring_index_of(h, tail);
    (*ring_slot(h, ring_index)).store(idx, Ordering::Relaxed);
    h.ring_tail.store(tail.wrapping_add(1), Ordering::Release);
}

/// Build a fully initialized, not-yet-published node. `value == None` creates
/// an intermediate (`FLAG_IM`) node.
unsafe fn new_node(
    h: &LpmTrieHeader,
    key: *const u8,
    prefixlen: u32,
    value: Option<*const u8>,
) -> u32 {
    let idx = alloc_node(h);
    if idx == NIL {
        return NIL;
    }
    let n = node_hdr(h, idx);
    n.child.get_unchecked(0).store(NIL, Ordering::Relaxed);
    n.child.get_unchecked(1).store(NIL, Ordering::Relaxed);
    n.prefixlen.store(prefixlen, Ordering::Relaxed);
    n.flags
        .store(if value.is_none() { FLAG_IM } else { 0 }, Ordering::Relaxed);
    atomic_store_bytes(
        node_data(h, idx),
        key_data(key),
        h.data_size as usize,
    );
    if let Some(value_ptr) = value {
        atomic_store_bytes(node_value(h, idx), value_ptr, h.value_size as usize);
    }
    idx
}

/// Lock-free lookup with the FIFO-ring retry protocol.
unsafe fn lookup_locked(
    h: &LpmTrieHeader,
    key: *const u8,
    key_prefix: u32,
    err_out: *mut i32,
) -> *mut u8 {
    for _ in 0..LOOKUP_ATTEMPTS {
        let tail = h.ring_tail.load(Ordering::Acquire);
        let mut found = NIL;
        let mut idx = h.root.load(Ordering::Acquire);
        // Bounds and depth keep a walk through a recycled node finite; the
        // ring check below then discards its result.
        let mut depth = 0u32;
        while idx < h.pool_size && depth <= h.max_prefixlen {
            let n = node_hdr(h, idx);
            let plen = n.prefixlen.load(Ordering::Acquire);
            let matchlen = longest_prefix_match(h, idx, plen, key, key_prefix);
            if (matchlen as u32) < plen {
                break;
            }
            if n.flags.load(Ordering::Acquire) & FLAG_IM == 0 {
                found = idx;
            }
            if matchlen == h.max_prefixlen as usize || (matchlen as u32) >= key_prefix {
                break;
            }
            let bit = extract_bit(
                key_data(key),
                plen as usize,
                h.max_prefixlen as usize,
            );
            idx = child_slot(n, bit).load(Ordering::Acquire);
            depth = depth.wrapping_add(1);
        }
        // Only nodes freed during the walk sit at ring positions >= tail; none
        // of them was rewritten unless allocation passed tail.
        fence(Ordering::Acquire);
        if h.ring_head.load(Ordering::Relaxed) > tail {
            continue;
        }
        if found == NIL {
            set_err(err_out, -(ENOENT as i32));
            return core::ptr::null_mut();
        }
        // The value is inline in the node, so distinct keys never alias and
        // the lookup allocates nothing. The FIFO ring keeps it readable after
        // the key is deleted until the ring cycles.
        return node_value(h, found);
    }
    // Freed nodes kept being recycled under the walk: skip like a contended
    // trylock; the C++ wrapper bumps its skip counter on this code.
    set_err(err_out, -(EBUSY as i32));
    core::ptr::null_mut()
}

/// Insert or update one key. Caller holds the writer lock.
unsafe fn update_locked(
    h: &LpmTrieHeader,
    key: *const u8,
    key_prefix: u32,
    value: *const u8,
    flags: u64,
) -> i64 {
    // `slot` addresses either `root` or a node's child field in the buffer.
    let mut slot: *const AtomicU32 = &h.root;
    let mut idx;
    let mut matchlen = 0usize;
    loop {
        idx = (*slot).load(Ordering::Relaxed);
        if idx == NIL {
            break;
        }
        let n = node_hdr(h, idx);
        let plen = n.prefixlen.load(Ordering::Relaxed);
        matchlen = longest_prefix_match(h, idx, plen, key, key_prefix);
        if plen as usize != matchlen || plen == key_prefix || plen == h.max_prefixlen {
            break;
        }
        let bit = extract_bit(
            key_data(key),
            plen as usize,
            h.max_prefixlen as usize,
        );
        slot = child_slot(n, bit);
    }

    // Same prefix: update the value in place; an intermediate node turns into
    // a real one once its value is written.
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
        atomic_store_bytes(node_value(h, idx), value, h.value_size as usize);
        if is_im {
            h.n_entries.fetch_add(1, Ordering::Relaxed);
            n.flags.store(0, Ordering::Release);
        }
        return 0;
    }

    if flags == BPF_EXIST {
        return -ENOENT;
    }
    if h.n_entries.load(Ordering::Relaxed) >= h.max_entries as u64 {
        return -ENOSPC;
    }
    let leaf = new_node(h, key, key_prefix, Some(value));
    if leaf == NIL {
        return -ENOMEM;
    }
    let mut top = leaf;
    if idx != NIL && matchlen == key_prefix as usize {
        // The new prefix covers idx: insert the leaf as idx's parent.
        let bit = extract_bit(node_data(h, idx), matchlen, h.max_prefixlen as usize);
        child_slot(node_hdr(h, leaf), bit)
            .store(idx, Ordering::Relaxed);
    } else if idx != NIL {
        // Split at matchlen with an intermediate node over both.
        top = new_node(h, key, matchlen as u32, None);
        if top == NIL {
            free_node(h, leaf);
            return -ENOMEM;
        }
        let bit = extract_bit(key_data(key), matchlen, h.max_prefixlen as usize);
        let top_node = node_hdr(h, top);
        child_slot(top_node, bit).store(leaf, Ordering::Relaxed);
        child_slot(top_node, bit ^ 1).store(idx, Ordering::Relaxed);
    }
    h.n_entries.fetch_add(1, Ordering::Relaxed);
    // Single-store publication: readers only ever see a complete subtree.
    (*slot).store(top, Ordering::Release);
    0
}

/// Remove one key. Caller holds the writer lock.
unsafe fn delete_locked(h: &LpmTrieHeader, key: *const u8, key_prefix: u32) -> i64 {
    let mut trim: *const AtomicU32 = &h.root;
    let mut trim2 = trim;
    let mut parent = NIL;
    let mut idx;
    let mut matchlen = 0usize;
    loop {
        idx = (*trim).load(Ordering::Relaxed);
        if idx == NIL {
            break;
        }
        let n = node_hdr(h, idx);
        let plen = n.prefixlen.load(Ordering::Relaxed);
        matchlen = longest_prefix_match(h, idx, plen, key, key_prefix);
        if plen as usize != matchlen || plen == key_prefix {
            break;
        }
        parent = idx;
        trim2 = trim;
        let bit = extract_bit(
            key_data(key),
            plen as usize,
            h.max_prefixlen as usize,
        );
        trim = child_slot(n, bit);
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
        // Two children: keep the node as an intermediate one.
        n.flags.store(FLAG_IM, Ordering::Release);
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
        let sibling = child_slot(p, sibling_bit).load(Ordering::Relaxed);
        (*trim2).store(sibling, Ordering::Release);
        h.n_entries.fetch_sub(1, Ordering::Relaxed);
        free_node(h, parent);
        free_node(h, idx);
        return 0;
    }
    let next = if child0 != NIL { child0 } else { child1 };
    (*trim).store(next, Ordering::Release);
    h.n_entries.fetch_sub(1, Ordering::Relaxed);
    free_node(h, idx);
    0
}

/// First-key-only iteration: return the leftmost real node's key.
unsafe fn get_next_key_locked(
    h: &LpmTrieHeader,
    key: *const u8,
    next_key: *mut u8,
) -> i32 {
    if !key.is_null() || h.root.load(Ordering::Acquire) == NIL {
        return -(ENOENT as i32);
    }
    for _ in 0..LOOKUP_ATTEMPTS {
        let tail = h.ring_tail.load(Ordering::Acquire);
        let mut found = NIL;
        let mut idx = h.root.load(Ordering::Acquire);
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
            depth = depth.wrapping_add(1);
        }
        if found != NIL {
            let n = node_hdr(h, found);
            next_key
                .cast::<u32>()
                .write_unaligned(n.prefixlen.load(Ordering::Acquire));
            atomic_load_bytes(
                node_data(h, found),
                next_key.add(4),
                h.data_size as usize,
            );
        }
        fence(Ordering::Acquire);
        if h.ring_head.load(Ordering::Relaxed) > tail {
            continue;
        }
        return if found == NIL {
            -(ENOENT as i32)
        } else {
            0
        };
    }
    -(EBUSY as i32)
}

// --- C ABI ----------------------------------------------------------------

/// Buffer size in bytes required for the given parameters, or 0 if invalid.
#[no_mangle]
pub extern "C" fn bpftime_lpm_trie_required_bytes(
    key_size: u32,
    value_size: u32,
    max_entries: u32,
) -> usize {
    geometry(key_size, value_size, max_entries)
        .map(|g| g.total)
        .unwrap_or(0)
}

/// Initialize an empty trie inside a caller-owned flat buffer. Returns 0 on
/// success, `-EINVAL` when the parameters are invalid or the buffer is too
/// small.
///
/// # Safety
/// `base..base + buffer_len` must be writable memory.
#[no_mangle]
pub unsafe extern "C" fn bpftime_lpm_trie_init(
    base: *mut u8,
    buffer_len: usize,
    key_size: u32,
    value_size: u32,
    max_entries: u32,
) -> i64 {
    let g = match geometry(key_size, value_size, max_entries) {
        Some(g) => g,
        None => return -EINVAL,
    };
    if base.is_null() || buffer_len < g.total {
        return -EINVAL;
    }
    let h = &mut *base.cast::<LpmTrieHeader>();
    h.magic = AtomicU32::new(MAGIC);
    h.root = AtomicU32::new(NIL);
    h.fresh = AtomicU32::new(0);
    h._pad0 = 0;
    h.n_entries = AtomicU64::new(0);
    h.ring_head = AtomicU64::new(0);
    h.ring_tail = AtomicU64::new(0);
    h.key_size = g.key_size;
    h.value_size = g.value_size;
    h.max_entries = g.max_entries;
    h.data_size = g.data_size;
    h.max_prefixlen = g.max_prefixlen;
    h.pool_size = g.pool_size;
    h._pad1 = 0;
    h.nodes_off = g.nodes_off;
    h.val_off = g.val_off;
    h.stride = g.stride;
    h.ring_off = g.ring_off;
    h.buffer_len = g.total;
    0
}

/// Look up the value stored for `key`. Returns a pointer to the inline value,
/// or NULL with `*err_out` set to `-ENOENT`, `-EINVAL`, or `-EBUSY`.
///
/// # Safety
/// `base` must be an initialized trie buffer and `key` must point to a
/// `bpf_lpm_trie_key` of the map's key size.
#[no_mangle]
pub unsafe extern "C" fn bpftime_lpm_trie_lookup(
    base: *mut u8,
    key: *const u8,
    err_out: *mut i32,
) -> *mut u8 {
    let h = match header(base) {
        Some(h) => h,
        None => {
            set_err(err_out, -(EINVAL as i32));
            return core::ptr::null_mut();
        }
    };
    if key.is_null() {
        set_err(err_out, -(EINVAL as i32));
        return core::ptr::null_mut();
    }
    let key_prefix = key_prefixlen(key);
    if key_prefix > h.max_prefixlen {
        set_err(err_out, -(EINVAL as i32));
        return core::ptr::null_mut();
    }
    lookup_locked(h, key, key_prefix, err_out)
}

/// Insert or update `key` with `value`. `flags` is one of BPF_ANY (0),
/// BPF_NOEXIST (1), BPF_EXIST (2). Writes are serialized by the caller's lock.
///
/// # Safety
/// `base` must be initialized, `key` must be a valid `bpf_lpm_trie_key` and
/// `value` must point to `value_size` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_lpm_trie_update(
    base: *mut u8,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    let h = match header(base) {
        Some(h) => h,
        None => return -EINVAL,
    };
    if key.is_null() || value.is_null() || flags > BPF_EXIST {
        return -EINVAL;
    }
    let key_prefix = key_prefixlen(key);
    if key_prefix > h.max_prefixlen {
        return -EINVAL;
    }
    update_locked(h, key, key_prefix, value, flags)
}

/// Delete `key`. Returns 0 on success or a negative errno.
///
/// # Safety
/// `base` must be initialized and `key` must be a valid `bpf_lpm_trie_key`.
#[no_mangle]
pub unsafe extern "C" fn bpftime_lpm_trie_delete(base: *mut u8, key: *const u8) -> i64 {
    let h = match header(base) {
        Some(h) => h,
        None => return -EINVAL,
    };
    if key.is_null() {
        return -EINVAL;
    }
    let key_prefix = key_prefixlen(key);
    if key_prefix > h.max_prefixlen {
        return -EINVAL;
    }
    delete_locked(h, key, key_prefix)
}

/// Return the first (leftmost real) key into `next_key`. Only the first key is
/// supported: a non-null `key` yields `-ENOENT`, matching the C++ behavior.
///
/// # Safety
/// `base` must be initialized and `next_key` must point to `key_size` writable
/// bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_lpm_trie_get_next_key(
    base: *mut u8,
    key: *const u8,
    next_key: *mut u8,
) -> i32 {
    let h = match header(base) {
        Some(h) => h,
        None => return -(EINVAL as i32),
    };
    if next_key.is_null() {
        return -(EINVAL as i32);
    }
    get_next_key_locked(h, key, next_key)
}

/// Number of values currently stored.
///
/// # Safety
/// `base` must be null or point to an initialized trie buffer.
#[no_mangle]
pub unsafe extern "C" fn bpftime_lpm_trie_entry_count(base: *const u8) -> u64 {
    match header(base as *mut u8) {
        Some(h) => h.n_entries.load(Ordering::Relaxed),
        None => 0,
    }
}


