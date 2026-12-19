//! no_std implementations of BPF_MAP_TYPE_QUEUE/STACK, BLOOM_FILTER and
//! STACK_TRACE over flat, pre-allocated shared-memory buffers.
//!
//! Every structure is `#[repr(C)]` and operates exclusively on raw pointers
//! handed over from the C++ adapters: no heap allocation, no panicking
//! indexing or arithmetic, and no locks of its own. Queue/Stack serialization
//! is provided by the adapter's robust SHM mutex; bloom and stack-trace maps
//! are lock-free and use only atomics.

use core::ptr;
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};

use crate::shm_atomic::atomic_cmp_bytes;

const EINVAL: i64 = -22;
const ENOENT: i64 = -2;
const E2BIG: i64 = -7;
const EEXIST: i64 = -17;

const EMPTY_SLOT: u32 = u32::MAX;
const SPARE_SLOTS: u32 = 64;

// ---------------------------------------------------------------------------
// BPF_MAP_TYPE_QUEUE (FIFO) and BPF_MAP_TYPE_STACK (LIFO)
const BPF_ANY: u64 = 0;
const BPF_EXIST: u64 = 2;
/// Flat circular buffer. `state` packs head in the low 32 bits and count in
/// the high 32 bits, so each mutation publishes with one release store.
#[repr(C)]
pub struct QueueStackMap {
    is_stack: u8,
    value_size: u32,
    max_entries: u32,
    data: *mut u8,
    state: *mut u64,
}

impl QueueStackMap {
    fn slot(&self, idx: u32) -> Option<*mut u8> {
        let off = (idx as usize).checked_mul(self.value_size as usize)?;
        if idx >= self.max_entries || off >= (self.max_entries as usize)
            .checked_mul(self.value_size as usize)?
        {
            return None;
        }
        Some(unsafe { self.data.add(off) })
    }

    fn load_state(&self) -> u64 {
        unsafe { AtomicU64::from_ptr(self.state).load(Ordering::Acquire) }
    }

    fn publish(&self, head: u32, count: u32) {
        let packed = ((count as u64) << 32) | head as u64;
        unsafe { AtomicU64::from_ptr(self.state).store(packed, Ordering::Release) }
    }

    fn next_index(&self, idx: u32) -> u32 {
        if idx + 1 == self.max_entries {
            0
        } else {
            idx + 1
        }
    }

    /// Index of the readable element: queue head, or the newest stack entry.
    fn read_index(&self, head: u32, count: u32) -> u32 {
        if self.is_stack == 0 {
            return head;
        }
        let off = count - 1;
        let rem = self.max_entries - head;
        if off < rem {
            head + off
        } else {
            off - rem
        }
    }

    fn tail_index(&self, head: u32, count: u32) -> u32 {
        let rem = self.max_entries - head;
        if count < rem {
            head + count
        } else {
            count - rem
        }
    }
}

/// # Safety
/// `data` must point to `value_size * max_entries` writable bytes and `state`
/// to one writable u64, both valid for the map's lifetime.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_init(
    h: *mut QueueStackMap,
    is_stack: u8,
    value_size: u32,
    max_entries: u32,
    data: *mut u8,
    state: *mut u64,
) {
    if h.is_null() {
        return;
    }
    ptr::write(
        h,
        QueueStackMap {
            is_stack,
            value_size,
            max_entries,
            data,
            state,
        },
    );
}

/// # Safety
/// `h` must reference an initialized map and `value` `value_size` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_push(
    h: *mut QueueStackMap,
    value: *const u8,
    flags: u64,
) -> i64 {
    if h.is_null() || value.is_null() {
        return EINVAL;
    }
    let m = &*h;
    if m.value_size == 0 || m.max_entries == 0 || (flags != BPF_ANY && flags != BPF_EXIST) {
        return EINVAL;
    }
    let s = m.load_state();
    let head = s as u32;
    let count = (s >> 32) as u32;
    if count >= m.max_entries {
        if flags != BPF_EXIST {
            return E2BIG;
        }
        let Some(dst) = m.slot(head) else {
            return EINVAL;
        };
        ptr::copy_nonoverlapping(value, dst, m.value_size as usize);
        m.publish(m.next_index(head), count);
        return 0;
    }
    let Some(dst) = m.slot(m.tail_index(head, count)) else {
        return EINVAL;
    };
    ptr::copy_nonoverlapping(value, dst, m.value_size as usize);
    m.publish(head, count + 1);
    0
}

/// Read the next element. With `pop == 0` this is peek; otherwise the element
/// leaves the ring. A null `value` only discards (used by delete).
/// # Safety
/// `h` must reference an initialized map; when non-null, `value` must accept `value_size` bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_read(
    h: *mut QueueStackMap,
    value: *mut u8,
    pop: u8,
) -> i64 {
    if h.is_null() {
        return EINVAL;
    }
    let m = &*h;
    if m.value_size == 0 || m.max_entries == 0 {
        return EINVAL;
    }
    let s = m.load_state();
    let head = s as u32;
    let count = (s >> 32) as u32;
    if count == 0 {
        return ENOENT;
    }
    if !value.is_null() {
        let Some(src) = m.slot(m.read_index(head, count)) else {
            return EINVAL;
        };
        ptr::copy_nonoverlapping(src, value, m.value_size as usize);
    }
    if pop != 0 {
        let new_head = if m.is_stack != 0 {
            head
        } else {
            m.next_index(head)
        };
        m.publish(new_head, count - 1);
    }
    0
}

/// # Safety
/// `h` must reference an initialized map; the returned pointer is valid until the next mutation.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_lookup(h: *mut QueueStackMap) -> *mut u8 {
    if h.is_null() {
        return ptr::null_mut();
    }
    let m = &*h;
    if m.value_size == 0 || m.max_entries == 0 {
        return ptr::null_mut();
    }
    let s = m.load_state();
    let count = (s >> 32) as u32;
    if count == 0 {
        return ptr::null_mut();
    }
    m.slot(m.read_index(s as u32, count))
        .unwrap_or_else(ptr::null_mut)
}

/// # Safety
/// `h` must reference an initialized map.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_current_size(h: *mut QueueStackMap) -> u64 {
    if h.is_null() {
        return 0;
    }
    (*h).load_state() >> 32
}

// ---------------------------------------------------------------------------
// BPF_MAP_TYPE_BLOOM_FILTER
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct BloomFilter {
    value_size: u32,
    nr_hashes: u32,
    seed: u32,
    bit_mask: u32,
    algo: u8, // 0 = DJB2, 1 = JHASH
    bits: *mut u8,
}

fn rot(x: u32, r: u32) -> u32 {
    x.rotate_left(r)
}

unsafe fn load_u32_le(p: *const u8) -> u32 {
    let mut b = [0u8; 4];
    ptr::copy_nonoverlapping(p, b.as_mut_ptr(), 4);
    u32::from_le_bytes(b)
}

/// Jenkins lookup3 final-mixing hash, matching the kernel jhash convention.
unsafe fn jhash(key: *const u8, len: u32, initval: u32) -> u32 {
    let mut a: u32 = 0xdeadbeefu32.wrapping_add(len).wrapping_add(initval);
    let mut b = a;
    let mut c = a;
    let mut k = key;
    let mut remaining = len;
    while remaining > 12 {
        a = a.wrapping_add(load_u32_le(k));
        b = b.wrapping_add(load_u32_le(k.add(4)));
        c = c.wrapping_add(load_u32_le(k.add(8)));
        a = a.wrapping_sub(c);
        a ^= rot(c, 4);
        c = c.wrapping_add(b);
        b = b.wrapping_sub(a);
        b ^= rot(a, 6);
        a = a.wrapping_add(c);
        c = c.wrapping_sub(b);
        c ^= rot(b, 8);
        b = b.wrapping_add(a);
        a = a.wrapping_sub(c);
        a ^= rot(c, 16);
        c = c.wrapping_add(b);
        b = b.wrapping_sub(a);
        b ^= rot(a, 19);
        a = a.wrapping_add(c);
        c = c.wrapping_sub(b);
        c ^= rot(b, 4);
        b = b.wrapping_add(a);
        remaining -= 12;
        k = k.add(12);
    }
    let byte = |off: u32| *k.add(off as usize) as u32;
    match remaining {
        12 => {
            c = c.wrapping_add(byte(11) << 24);
            c = c.wrapping_add(byte(10) << 16);
            c = c.wrapping_add(byte(9) << 8);
            c = c.wrapping_add(byte(8));
            b = b.wrapping_add(byte(7) << 24);
            b = b.wrapping_add(byte(6) << 16);
            b = b.wrapping_add(byte(5) << 8);
            b = b.wrapping_add(byte(4));
            a = a.wrapping_add(byte(3) << 24);
            a = a.wrapping_add(byte(2) << 16);
            a = a.wrapping_add(byte(1) << 8);
            a = a.wrapping_add(byte(0));
        }
        11 => {
            c = c.wrapping_add(byte(10) << 16);
            c = c.wrapping_add(byte(9) << 8);
            c = c.wrapping_add(byte(8));
            b = b.wrapping_add(byte(7) << 24);
            b = b.wrapping_add(byte(6) << 16);
            b = b.wrapping_add(byte(5) << 8);
            b = b.wrapping_add(byte(4));
            a = a.wrapping_add(byte(3) << 24);
            a = a.wrapping_add(byte(2) << 16);
            a = a.wrapping_add(byte(1) << 8);
            a = a.wrapping_add(byte(0));
        }
        10 => {
            c = c.wrapping_add(byte(9) << 8);
            c = c.wrapping_add(byte(8));
            b = b.wrapping_add(byte(7) << 24);
            b = b.wrapping_add(byte(6) << 16);
            b = b.wrapping_add(byte(5) << 8);
            b = b.wrapping_add(byte(4));
            a = a.wrapping_add(byte(3) << 24);
            a = a.wrapping_add(byte(2) << 16);
            a = a.wrapping_add(byte(1) << 8);
            a = a.wrapping_add(byte(0));
        }
        9 => {
            c = c.wrapping_add(byte(8));
            b = b.wrapping_add(byte(7) << 24);
            b = b.wrapping_add(byte(6) << 16);
            b = b.wrapping_add(byte(5) << 8);
            b = b.wrapping_add(byte(4));
            a = a.wrapping_add(byte(3) << 24);
            a = a.wrapping_add(byte(2) << 16);
            a = a.wrapping_add(byte(1) << 8);
            a = a.wrapping_add(byte(0));
        }
        8 => {
            b = b.wrapping_add(byte(7) << 24);
            b = b.wrapping_add(byte(6) << 16);
            b = b.wrapping_add(byte(5) << 8);
            b = b.wrapping_add(byte(4));
            a = a.wrapping_add(byte(3) << 24);
            a = a.wrapping_add(byte(2) << 16);
            a = a.wrapping_add(byte(1) << 8);
            a = a.wrapping_add(byte(0));
        }
        7 => {
            b = b.wrapping_add(byte(6) << 16);
            b = b.wrapping_add(byte(5) << 8);
            b = b.wrapping_add(byte(4));
            a = a.wrapping_add(byte(3) << 24);
            a = a.wrapping_add(byte(2) << 16);
            a = a.wrapping_add(byte(1) << 8);
            a = a.wrapping_add(byte(0));
        }
        6 => {
            b = b.wrapping_add(byte(5) << 8);
            b = b.wrapping_add(byte(4));
            a = a.wrapping_add(byte(3) << 24);
            a = a.wrapping_add(byte(2) << 16);
            a = a.wrapping_add(byte(1) << 8);
            a = a.wrapping_add(byte(0));
        }
        5 => {
            b = b.wrapping_add(byte(4));
            a = a.wrapping_add(byte(3) << 24);
            a = a.wrapping_add(byte(2) << 16);
            a = a.wrapping_add(byte(1) << 8);
            a = a.wrapping_add(byte(0));
        }
        4 => {
            a = a.wrapping_add(byte(3) << 24);
            a = a.wrapping_add(byte(2) << 16);
            a = a.wrapping_add(byte(1) << 8);
            a = a.wrapping_add(byte(0));
        }
        3 => {
            a = a.wrapping_add(byte(2) << 16);
            a = a.wrapping_add(byte(1) << 8);
            a = a.wrapping_add(byte(0));
        }
        2 => {
            a = a.wrapping_add(byte(1) << 8);
            a = a.wrapping_add(byte(0));
        }
        1 => a = a.wrapping_add(byte(0)),
        _ => return c,
    }
    c ^= b;
    c = c.wrapping_sub(rot(b, 14));
    a ^= c;
    a = a.wrapping_sub(rot(c, 11));
    b ^= a;
    b = b.wrapping_sub(rot(a, 25));
    c ^= b;
    c = c.wrapping_sub(rot(b, 16));
    a ^= c;
    a = a.wrapping_sub(rot(c, 4));
    b ^= a;
    b = b.wrapping_sub(rot(a, 14));
    c ^= b;
    c = c.wrapping_sub(rot(b, 24));
    c
}

impl BloomFilter {
    unsafe fn hash_value(&self, value: *const u8, hash_index: u32) -> Option<u32> {
        let hash = if self.algo != 0 {
            jhash(
                value,
                self.value_size,
                self.seed.wrapping_add(hash_index),
            )
        } else {
            let mut h = self
                .seed
                .wrapping_add(hash_index.wrapping_mul(0x9e3779b9));
            for i in 0..self.value_size {
                h = (h << 5).wrapping_add(h).wrapping_add(*value.add(i as usize) as u32);
            }
            h ^= h >> 16;
            h = h.wrapping_mul(0x85ebca6b);
            h ^= h >> 13;
            h = h.wrapping_mul(0xc2b2ae35);
            h ^= h >> 16;
            h
        };
        Some(hash & self.bit_mask)
    }
}

/// Number of bits in the power-of-two bitset for the given map geometry;
/// 0 signals an invalid geometry.
#[no_mangle]
pub extern "C" fn bpftime_rs_bloom_bits_needed(max_entries: u32, nr_hashes: u32) -> u64 {
    let Some(raw) = (max_entries as u64)
        .checked_mul(nr_hashes as u64)
        .and_then(|v| v.checked_mul(7))
        .map(|v| v / 5)
    else {
        return 0;
    };
    let bits = raw.clamp(64, 1u64 << 31);
    let mut rounded = 1u64;
    while rounded < bits {
        let Some(next) = rounded.checked_mul(2) else {
            return 0;
        };
        rounded = next;
    }
    rounded
}

/// # Safety
/// `bits` must point to `(bit_mask + 1) / 8` writable bytes, zeroed by the
/// caller; all other arguments describe that same allocation.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_bloom_init(
    h: *mut BloomFilter,
    value_size: u32,
    nr_hashes: u32,
    seed: u32,
    bit_mask: u32,
    algo: u8,
    bits: *mut u8,
) {
    if h.is_null() {
        return;
    }
    ptr::write(
        h,
        BloomFilter {
            value_size,
            nr_hashes,
            seed,
            bit_mask,
            algo,
            bits,
        },
    );
}

/// # Safety
/// `h` must reference an initialized filter and `value` `value_size` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_bloom_push(
    h: *mut BloomFilter,
    value: *const u8,
    flags: u64,
) -> i64 {
    if h.is_null() || value.is_null() || flags != BPF_ANY {
        return EINVAL;
    }
    let m = &*h;
    if m.value_size == 0 || m.nr_hashes == 0 || m.bits.is_null() {
        return EINVAL;
    }
    for i in 0..m.nr_hashes {
        let Some(idx) = m.hash_value(value, i) else {
            return EINVAL;
        };
        AtomicU8::from_ptr(m.bits.add((idx >> 3) as usize))
            .fetch_or(1u8 << (idx & 7), Ordering::Release);
    }
    0
}

/// # Safety
/// `h` must reference an initialized filter and `value` `value_size` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_bloom_peek(
    h: *mut BloomFilter,
    value: *const u8,
) -> i64 {
    if h.is_null() || value.is_null() {
        return EINVAL;
    }
    let m = &*h;
    if m.value_size == 0 || m.nr_hashes == 0 || m.bits.is_null() {
        return EINVAL;
    }
    for i in 0..m.nr_hashes {
        let Some(idx) = m.hash_value(value, i) else {
            return EINVAL;
        };
        let byte = AtomicU8::from_ptr(m.bits.add((idx >> 3) as usize))
            .load(Ordering::Acquire);
        if byte & (1u8 << (idx & 7)) == 0 {
            return ENOENT;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// BPF_MAP_TYPE_STACK_TRACE
// ---------------------------------------------------------------------------

/// Direct-indexed bucket table plus a pre-allocated slot pool. Word 0 of each
/// slot chains free slots; the stack frames start at word 1.
#[repr(C)]
pub struct StackTraceMap {
    max_entries: u32,
    max_stack_entries: u32,
    pool_size: u32,
    stride: u32,
    buckets: *mut u32,
    slots: *mut u64,
    free_head: *mut u64,
}

impl StackTraceMap {
    fn slot_word(&self, idx: u32, word: u32) -> Option<*mut u64> {
        let off = (idx as usize)
            .checked_mul(self.stride as usize)?
            .checked_add(word as usize)?;
        if idx >= self.pool_size || off >= (self.pool_size as usize)
            .checked_mul(self.stride as usize)?
        {
            return None;
        }
        Some(unsafe { self.slots.add(off) })
    }
    /// Base pointer of slot `idx`; one bounds/overflow check per slot instead
    /// of one per word. Caller proves `idx < pool_size`.
    fn slot_base(&self, idx: u32) -> Option<*mut u64> {
        let off = (idx as usize).checked_mul(self.stride as usize)?;
        if idx >= self.pool_size {
            return None;
        }
        Some(unsafe { self.slots.add(off) })
    }
    fn alloc_slot(&self) -> u32 {
        let fh = unsafe { AtomicU64::from_ptr(self.free_head) };
        loop {
            let old = fh.load(Ordering::Acquire);
            let idx = old as u32;
            if idx == EMPTY_SLOT {
                return EMPTY_SLOT;
            }
            let Some(next_p) = self.slot_word(idx, 0) else {
                return EMPTY_SLOT;
            };
            let next = unsafe { AtomicU64::from_ptr(next_p).load(Ordering::Relaxed) } as u32;
            let tag = (old & 0xffff_ffff_0000_0000).wrapping_add(1u64 << 32);
            let desired = tag | next as u64;
            if fh
                .compare_exchange(old, desired, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return idx;
            }
        }
    }

    fn free_slot(&self, idx: u32) {
        let fh = unsafe { AtomicU64::from_ptr(self.free_head) };
        loop {
            let old = fh.load(Ordering::Acquire);
            if let Some(p) = self.slot_word(idx, 0) {
                unsafe { AtomicU64::from_ptr(p).store(old as u32 as u64, Ordering::Relaxed) };
            }
            let tag = (old & 0xffff_ffff_0000_0000).wrapping_add(1u64 << 32);
            let desired = tag | idx as u64;
            if fh
                .compare_exchange(old, desired, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return;
            }
        }
    }

    unsafe fn frames_equal(
        &self,
        slot_idx: u32,
        n: u32,
        frames: *const u64,
        by_hash: bool,
    ) -> bool {
        if by_hash {
            return true;
        }
        let Some(base) = self.slot_base(slot_idx) else {
            return false;
        };
        if AtomicU64::from_ptr(base).load(Ordering::Relaxed) as u32 != n {
            return false;
        }
        if n == 0 {
            return true;
        }
        let Some(words) = (n as usize).checked_mul(8) else {
            return false;
        };
        let data_p = unsafe { base.add(1) };
        atomic_cmp_bytes(data_p as *const u8, frames as *const u8, words)
    }
}

/// Validate the geometry and report slot-pool layout. Returns 1 on success,
/// 0 when the geometry cannot be represented.
///
/// # Safety
/// Each non-null output pointer must reference a writable object of its type.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_layout(
    max_entries: u32,
    max_stack_entries: u32,
    out_pool_size: *mut u32,
    out_stride: *mut u32,
    out_slots_bytes: *mut u64,
) -> u8 {
    if max_entries == 0 {
        return 0;
    }
    let pool_size = match max_entries.checked_add(SPARE_SLOTS) {
        Some(v) if v < EMPTY_SLOT => v,
        _ => return 0,
    };
    let stride = match max_stack_entries.checked_add(1) {
        Some(v) => v,
        None => return 0,
    };
    let slots_words = match (pool_size as usize).checked_mul(stride as usize) {
        Some(v) => v,
        None => return 0,
    };
    let slots_bytes = match slots_words.checked_mul(core::mem::size_of::<u64>()) {
        Some(v) => v,
        None => return 0,
    };
    unsafe {
        if !out_pool_size.is_null() {
            ptr::write(out_pool_size, pool_size);
        }
        if !out_stride.is_null() {
            ptr::write(out_stride, stride);
        }
        if !out_slots_bytes.is_null() {
            ptr::write(out_slots_bytes, slots_bytes as u64);
        }
    }
    1
}

/// # Safety
/// `buckets` must hold `max_entries` u32 entries, `slots` the slot pool sized
/// per `bpftime_rs_stacktrace_layout`, and `free_head` one u64.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_init(
    h: *mut StackTraceMap,
    max_entries: u32,
    max_stack_entries: u32,
    pool_size: u32,
    stride: u32,
    buckets: *mut u32,
    slots: *mut u64,
    free_head: *mut u64,
) {
    if h.is_null() {
        return;
    }
    ptr::write(
        h,
        StackTraceMap {
            max_entries,
            max_stack_entries,
            pool_size,
            stride,
            buckets,
            slots,
            free_head,
        },
    );
    if max_entries == 0 || buckets.is_null() || slots.is_null() || free_head.is_null() {
        return;
    }
    for i in 0..max_entries {
        AtomicU32::from_ptr(buckets.add(i as usize)).store(EMPTY_SLOT, Ordering::Relaxed);
    }
    for i in 0..pool_size {
        let next = if i + 1 < pool_size { (i + 1) as u64 } else { EMPTY_SLOT as u64 };
        if let Some(p) = (*h).slot_word(i, 0) {
            AtomicU64::from_ptr(p).store(next, Ordering::Relaxed);
        }
    }
    AtomicU64::from_ptr(free_head).store(0, Ordering::Relaxed);
}

/// 64-bit mixing step shared with the C++ stack-trace bucket hash.
#[inline]
fn combine_hash(seed: u64, v: u64) -> u64 {
    seed ^ v
        .wrapping_add(0x9e3779b97f4a7c15)
        .wrapping_add(seed.wrapping_shl(6))
        .wrapping_add(seed >> 2)
}

/// Hash used to pick the bucket; identical to the kernel stackid hash mix.
/// # Safety
/// When non-null, `frames` must reference `count` readable u64 values.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_stack_frames(
    frames: *const u64,
    count: usize,
) -> u64 {
    let mut seed = combine_hash(0, count as u64);
    for i in 0..count {
        let v = if frames.is_null() {
            0
        } else {
            ptr::read(frames.add(i))
        };
        seed = combine_hash(seed, v);
    }
    seed
}

/// # Safety
/// `h` must reference an initialized table; when non-null, `frames` must reference `count` u64 values.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_fill(
    h: *mut StackTraceMap,
    frames: *const u64,
    count: usize,
    discard_old_one: u8,
    compare_only_by_hash: u8,
) -> i64 {
    if h.is_null() || (*h).max_entries == 0 {
        return EINVAL;
    }
    let m = &*h;
    let n = core::cmp::min(count, m.max_stack_entries as usize) as u32;
    let hash = bpftime_rs_hash_stack_frames(frames, count);
    let id = (hash % m.max_entries as u64) as u32;
    let bucket_p = AtomicU32::from_ptr(m.buckets.add(id as usize));
    let cur = bucket_p.load(Ordering::Acquire);
    if cur != EMPTY_SLOT {
        if m.frames_equal(cur, n, frames, compare_only_by_hash != 0) {
            return id as i64;
        }
        if discard_old_one == 0 {
            return EEXIST;
        }
    }
    let new_idx = m.alloc_slot();
    if new_idx == EMPTY_SLOT {
        return E2BIG;
    }
    let Some(base) = m.slot_base(new_idx) else {
        return EINVAL;
    };
    AtomicU64::from_ptr(base).store(n as u64, Ordering::Relaxed);
    for j in 0..n {
        let v = if frames.is_null() {
            0
        } else {
            ptr::read(frames.add(j as usize))
        };
        AtomicU64::from_ptr(base.add(j as usize + 1))
            .store(v, Ordering::Relaxed);
    }
    for j in n..m.max_stack_entries {
        AtomicU64::from_ptr(base.add(j as usize + 1))
            .store(0, Ordering::Relaxed);
    }
    if discard_old_one == 0 {
        match bucket_p.compare_exchange(
            EMPTY_SLOT,
            new_idx,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return id as i64,
            Err(expected) => {
                m.free_slot(new_idx);
                if m.frames_equal(expected, n, frames, compare_only_by_hash != 0) {
                    return id as i64;
                }
                return EEXIST;
            }
        }
    }
    let old_idx = bucket_p.swap(new_idx, Ordering::AcqRel);
    if old_idx != EMPTY_SLOT {
        m.free_slot(old_idx);
    }
    id as i64
}

/// # Safety
/// `h` must reference an initialized table; the returned pointer is valid until the next mutation.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_lookup(
    h: *mut StackTraceMap,
    key: u32,
) -> *mut u64 {
    if h.is_null() || (*h).max_entries == 0 || key >= (*h).max_entries {
        return ptr::null_mut();
    }
    let m = &*h;
    let idx = AtomicU32::from_ptr(m.buckets.add(key as usize)).load(Ordering::Acquire);
    if idx == EMPTY_SLOT {
        return ptr::null_mut();
    }
    m.slot_base(idx)
        .map(|base| unsafe { base.add(1) })
        .unwrap_or_else(ptr::null_mut)
}

/// # Safety
/// `h` must reference an initialized table; when non-null, `value_out` must accept the full value.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_remove(
    h: *mut StackTraceMap,
    key: u32,
    value_out: *mut u64,
) -> i64 {
    if h.is_null() {
        return EINVAL;
    }
    let m = &*h;
    if m.max_entries == 0 || key >= m.max_entries {
        return ENOENT;
    }
    let bucket_p = AtomicU32::from_ptr(m.buckets.add(key as usize));
    let old_idx = bucket_p.swap(EMPTY_SLOT, Ordering::AcqRel);
    if old_idx == EMPTY_SLOT {
        return ENOENT;
    }
    if !value_out.is_null() && m.max_stack_entries > 0 {
        if let Some(base) = m.slot_base(old_idx) {
            for j in 0..m.max_stack_entries {
                ptr::write(
                    value_out.add(j as usize),
                    AtomicU64::from_ptr(unsafe { base.add(j as usize + 1) })
                        .load(Ordering::Acquire),
                );
            }
        }
    }
    m.free_slot(old_idx);
    0
}

/// # Safety
/// `h` must reference an initialized table and `next_key` one writable u32.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_next_key(
    h: *mut StackTraceMap,
    key: *const u32,
    next_key: *mut u32,
) -> i64 {
    if h.is_null() || next_key.is_null() {
        return EINVAL;
    }
    let m = &*h;
    if m.max_entries == 0 {
        return EINVAL;
    }
    let start = if key.is_null() {
        0u32
    } else {
        let k = ptr::read(key);
        if k >= m.max_entries {
            return ENOENT;
        }
        match k.checked_add(1) {
            Some(v) => v,
            None => return ENOENT,
        }
    };
    for i in start..m.max_entries {
        let idx = AtomicU32::from_ptr(m.buckets.add(i as usize)).load(Ordering::Acquire);
        if idx != EMPTY_SLOT {
            ptr::write(next_key, i);
            return 0;
        }
    }
    ENOENT
}
