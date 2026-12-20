//! Preallocated queue, stack, bloom and stack trace maps.
use core::ptr;
use crate::shm_atomic::ShmView;
#[repr(C)]
pub struct QueueStackMap {
    is_stack: u8,
    value_size: u32,
    max_entries: u32,
    data: *mut u8,
    state: *mut u64,
}
#[repr(C)]
pub struct BloomFilter {
    value_size: u32,
    nr_hashes: u32,
    seed: u32,
    bit_mask: u32,
    algo: u8,
    bits: *mut u8,
}
#[repr(C)]
pub struct StackTraceMap {
    max_entries: u32,
    max_stack_entries: u32,
    pool_size: u32,
    stride: u32,
    buckets: *mut u64,
    slots: *mut u64,
    free_head: *mut u64,
}
#[forbid(unsafe_code)]
mod core_safe {
//! Algorithms over caller-owned, preallocated shared memory. FFI descriptors
//! must point to valid geometry and aligned buffers; queue calls hold the
//! existing robust mutex. Frame inputs may be unaligned. No pointers persist.
use core::{ptr, sync::atomic::{AtomicU64, Ordering, Ordering::*}};
use crate::shm_atomic::ShmView;
const EMPTY: u32 = u32::MAX;
pub(super) struct QueueStackMap {
    pub(super) is_stack: u8,
    pub(super) value_size: u32,
    pub(super) max_entries: u32,
    pub(super) data: ShmView,
    pub(super) state: ShmView,
}
impl QueueStackMap {
    fn state(&self) -> Option<&AtomicU64> { self.state.atomic_u64(0) }
    fn index(&self, head: u32, offset: u32) -> u32 {
        (head as u64 + offset as u64).checked_rem(self.max_entries as u64).unwrap_or(0) as u32
    }
    fn slot(&self, index: u32) -> usize { (index as usize).checked_mul(self.value_size as usize).unwrap_or(usize::MAX) }
}
pub(super) fn bpftime_rs_queue_stack_push(h: &QueueStackMap, value: &[u8], flags: u64) -> i64 {
    let m = h;
    if value.is_empty() || m.value_size == 0 || m.max_entries == 0 || (flags != 0 && flags != 2) { return -22; }
    let s = load(m.state(), Acquire);
    let (head, count) = (s as u32, (s >> 32) as u32);
    let (slot, next, size) = if count == m.max_entries {
        if flags != 2 { return -7; }
        (head, m.index(head, 1), count)
    } else { (m.index(head, count), head, count + 1) };
    if !m.data.write_bytes(m.slot(slot), value) { return -22; }
    store(m.state(), (size as u64) << 32 | next as u64, Release);
    0
}
pub(super) fn bpftime_rs_queue_stack_read(h: &QueueStackMap, value: Option<&mut [u8]>, pop: u8) -> i64 {
    let m = h;
    if m.value_size == 0 || m.max_entries == 0 { return -2; }
    let s = load(m.state(), Acquire);
    let (head, count) = (s as u32, (s >> 32) as u32);
    if count == 0 { return -2; }
    let slot = if m.is_stack == 0 { head } else { m.index(head, count - 1) };
    if let Some(value) = value { if !m.data.read_bytes(m.slot(slot), value) { return -22; } }
    if pop != 0 {
        let next = if m.is_stack == 0 { m.index(head, 1) } else { head };
        store(m.state(), ((count - 1) as u64) << 32 | next as u64, Release);
    }
    0
}
pub(super) fn bpftime_rs_queue_stack_lookup(h: &QueueStackMap) -> *mut u8 {
    let m = h;
    let s = load(m.state(), Acquire);
    let count = (s >> 32) as u32;
    if count == 0 || m.max_entries == 0 { return ptr::null_mut(); }
    let slot = if m.is_stack == 0 { s as u32 } else { m.index(s as u32, count - 1) };
    m.data.ptr(m.slot(slot), 0).unwrap_or(ptr::null_mut())
}
pub(super) fn bpftime_rs_queue_stack_current_size(h: &QueueStackMap) -> u64 {
    load(h.state(), Acquire) >> 32
}
pub(super) struct BloomFilter {
    pub(super) value_size: u32,
    pub(super) nr_hashes: u32,
    pub(super) seed: u32,
    pub(super) bit_mask: u32,
    pub(super) algo: u8,
    pub(super) bits: ShmView,
}
// Jenkins lookup3: assemble the tail once instead of duplicating all 12 cases.
fn jhash(mut key: &[u8], len: u32, seed: u32) -> u32 {
    let mut a = 0xdeadbeefu32.wrapping_add(len).wrapping_add(seed);
    let (mut b, mut c, mut left) = (a, a, len);
    while left > 12 {
        a = a.wrapping_add(word32(key, 0));
        b = b.wrapping_add(word32(key, 4));
        c = c.wrapping_add(word32(key, 8));
        a = a.wrapping_sub(c) ^ c.rotate_left(4); c = c.wrapping_add(b);
        b = b.wrapping_sub(a) ^ a.rotate_left(6); a = a.wrapping_add(c);
        c = c.wrapping_sub(b) ^ b.rotate_left(8); b = b.wrapping_add(a);
        a = a.wrapping_sub(c) ^ c.rotate_left(16); c = c.wrapping_add(b);
        b = b.wrapping_sub(a) ^ a.rotate_left(19); a = a.wrapping_add(c);
        c = c.wrapping_sub(b) ^ b.rotate_left(4); b = b.wrapping_add(a);
        left -= 12;
        key = key.get(12..).unwrap_or(&[]);
    }
    if left == 0 { return c; }
    for i in 0..left {
        let byte = (key.get(i as usize).copied().unwrap_or(0) as u32) << ((i % 4) * 8);
        match i / 4 {
            0 => a = a.wrapping_add(byte),
            1 => b = b.wrapping_add(byte),
            _ => c = c.wrapping_add(byte),
        }
    }
    c = (c ^ b).wrapping_sub(b.rotate_left(14));
    a = (a ^ c).wrapping_sub(c.rotate_left(11));
    b = (b ^ a).wrapping_sub(a.rotate_left(25));
    c = (c ^ b).wrapping_sub(b.rotate_left(16));
    a = (a ^ c).wrapping_sub(c.rotate_left(4));
    b = (b ^ a).wrapping_sub(a.rotate_left(14));
    (c ^ b).wrapping_sub(b.rotate_left(24))
}
pub(super) fn bpftime_rs_bloom_bits_needed(entries: u32, hashes: u32) -> u64 {
    ((entries as u64 * hashes as u64).saturating_mul(7) / 5).clamp(64, 1 << 31).next_power_of_two()
}
impl BloomFilter {
    fn apply(&self, value: &[u8], push: bool) -> i64 {
        if value.is_empty() || self.value_size == 0 || self.nr_hashes == 0 { return -22; }
        for i in 0..self.nr_hashes {
            let hash = if self.algo != 0 { jhash(value, self.value_size, self.seed.wrapping_add(i)) } else {
                let mut h = self.seed.wrapping_add(i.wrapping_mul(0x9e3779b9));
                for j in 0..self.value_size { h = h.wrapping_mul(33).wrapping_add(value.get(j as usize).copied().unwrap_or(0) as u32); }
                h = (h ^ (h >> 16)).wrapping_mul(0x85ebca6b);
                h = (h ^ (h >> 13)).wrapping_mul(0xc2b2ae35);
                h ^ (h >> 16)
            } & self.bit_mask;
            let Some(byte) = self.bits.atomic_u8((hash >> 3) as usize) else { return -22; };
            let bit = 1 << (hash & 7);
            if push { byte.fetch_or(bit, Release); } else if byte.load(Acquire) & bit == 0 { return -2; }
        }
        0
    }
}
pub(super) fn bpftime_rs_bloom_push(h: &BloomFilter, value: &[u8], flags: u64) -> i64 {
    if flags != 0 { return -22; }
    h.apply(value, true)
}
pub(super) fn bpftime_rs_bloom_peek(h: &BloomFilter, value: &[u8]) -> i64 {
    h.apply(value, false)
}
pub(super) struct StackTraceMap {
    pub(super) max_entries: u32,
    pub(super) max_stack_entries: u32,
    pub(super) pool_size: u32,
    pub(super) stride: u32,
    pub(super) buckets: ShmView,
    pub(super) slots: ShmView,
    pub(super) free_head: ShmView,
}
impl StackTraceMap {
    fn slot(&self, i: u32) -> usize { (i as usize).checked_mul(self.stride as usize).and_then(|v| v.checked_mul(8)).unwrap_or(usize::MAX) }
    fn bucket(&self, i: u32) -> Option<&AtomicU64> { (i as usize).checked_mul(8).and_then(|off| self.buckets.atomic_u64(off)) }
    // An ABA tag protects free-list publication; slots are never unmapped.
    fn transfer(&self, returned: Option<u32>) -> u32 {
        let Some(head) = self.free_head.atomic_u64(0) else { return EMPTY; };
        let mut old = head.load(Acquire);
        loop {
            let index = old as u32;
            let next = if let Some(i) = returned {
                store(self.slots.atomic_u64(self.slot(i)), index as u64, Relaxed);
                i
            } else {
                if index == EMPTY { return EMPTY; }
                load(self.slots.atomic_u64(self.slot(index)), Relaxed) as u32
            };
            let tagged = (old & 0xffffffff00000000).wrapping_add(1 << 32) | next as u64;
            match head.compare_exchange_weak(old, tagged, AcqRel, Acquire) {
                Ok(_) => return index,
                Err(current) => old = current,
            }
        }
    }
    fn equal(&self, i: u32, n: u32, frames: &[u8], by_hash: bool) -> bool {
        if by_hash { return true; }
        let slot = self.slot(i);
        load(self.slots.atomic_u64(slot), Relaxed) as u32 == n && (0..n as usize).all(|j| {
            load(self.slots.atomic_u64(slot.saturating_add((j + 1).saturating_mul(8))), Acquire) == frame(frames, j)
        })
    }
}
pub(super) fn bpftime_rs_stacktrace_init(h: &StackTraceMap) {
    let m = h;
    for i in 0..m.max_entries { store(m.bucket(i), EMPTY as u64, Relaxed); }
    for i in 0..m.pool_size {
        let next = if i + 1 < m.pool_size { i + 1 } else { EMPTY };
        store(m.slots.atomic_u64(m.slot(i)), next as u64, Relaxed);
    }
    store(m.free_head.atomic_u64(0), 0, Relaxed);
}
fn combine(seed: u64, value: u64) -> u64 {
    seed ^ value.wrapping_add(0x9e3779b97f4a7c15).wrapping_add(seed << 6).wrapping_add(seed >> 2)
}
pub(super) fn bpftime_rs_hash_stack_frames(frames: &[u8], count: usize) -> u64 {
    (0..count).fold(combine(0, count as u64), |seed, i| combine(seed, frame(frames, i)))
}
pub(super) fn bpftime_rs_stacktrace_fill(h: &StackTraceMap, frames: &[u8], count: usize, reuse: u8, fast: u8) -> i64 {
    let m = h;
    if m.max_entries == 0 { return -22; }
    let n = count.min(m.max_stack_entries as usize) as u32;
    let id = bpftime_rs_hash_stack_frames(frames, count).checked_rem(m.max_entries as u64).unwrap_or(0) as u32;
    let Some(bucket) = m.bucket(id) else { return -22; };
    let current = bucket.load(Acquire) as u32;
    if current != EMPTY {
        if m.equal(current, n, frames, fast != 0) { return id as i64; }
        if reuse == 0 { return -17; }
    }
    let index = m.transfer(None);
    if index == EMPTY { return -7; }
    let slot = m.slot(index);
    store(m.slots.atomic_u64(slot), n as u64, Relaxed);
    for i in 0..m.max_stack_entries as usize {
        let value = if i < n as usize { frame(frames, i) } else { 0 };
        store(m.slots.atomic_u64(slot.saturating_add((i + 1).saturating_mul(8))), value, Relaxed);
    }
    if reuse == 0 {
        if let Err(old) = bucket.compare_exchange(EMPTY as u64, index as u64, AcqRel, Acquire) {
            m.transfer(Some(index));
            return if m.equal(old as u32, n, frames, fast != 0) { id as i64 } else { -17 };
        }
    } else {
        let old = bucket.swap(index as u64, AcqRel) as u32;
        if old != EMPTY { m.transfer(Some(old)); }
    }
    id as i64
}
pub(super) fn bpftime_rs_stacktrace_lookup(h: &StackTraceMap, key: u32) -> *mut u64 {
    let m = h;
    if key >= m.max_entries { return ptr::null_mut(); }
    let index = load(m.bucket(key), Acquire) as u32;
    if index == EMPTY { ptr::null_mut() } else { m.slots.ptr(m.slot(index).saturating_add(8), 0).unwrap_or(ptr::null_mut()).cast() }
}
pub(super) fn bpftime_rs_stacktrace_remove(h: &StackTraceMap, key: u32, out: Option<&mut [u8]>) -> i64 {
    let m = h;
    if key >= m.max_entries { return -2; }
    let index = m.bucket(key).map(|b| b.swap(EMPTY as u64, AcqRel)).unwrap_or(EMPTY as u64) as u32;
    if index == EMPTY { return -2; }
    if let Some(out) = out {
        for (i, dst) in out.chunks_exact_mut(8).enumerate() {
            let value = load(m.slots.atomic_u64(m.slot(index).saturating_add((i + 1).saturating_mul(8))), Acquire);
            for (d, s) in dst.iter_mut().zip(value.to_ne_bytes()) { *d = s; }
        }
    }
    m.transfer(Some(index));
    0
}
pub(super) fn bpftime_rs_stacktrace_next_key(h: &StackTraceMap, key: Option<u32>, next: &mut u32) -> i64 {
    let m = h;
    let start = if key.is_none() { 0 } else {
        let k = key.unwrap_or(0);
        if k >= m.max_entries { return -2; }
        k + 1
    };
    for i in start..m.max_entries {
        if load(m.bucket(i), Acquire) != EMPTY as u64 { *next = i; return 0; }
    }
    -2
}

fn load(word: Option<&AtomicU64>, order: Ordering) -> u64 { word.map(|w| w.load(order)).unwrap_or(EMPTY as u64) }
fn store(word: Option<&AtomicU64>, value: u64, order: Ordering) { if let Some(w) = word { w.store(value, order); } }
fn frame(bytes: &[u8], i: usize) -> u64 {
    let mut word = [0; 8];
    if let Some(src) = i.checked_mul(8).and_then(|off| off.checked_add(8).and_then(|end| bytes.get(off..end))) {
        for (d, s) in word.iter_mut().zip(src) { *d = *s; }
    }
    u64::from_ne_bytes(word)
}
fn word32(bytes: &[u8], off: usize) -> u32 {
    let mut word = [0; 4];
    for (d, s) in word.iter_mut().zip(bytes.get(off..).unwrap_or(&[])) { *d = *s; }
    u32::from_le_bytes(word)
}

}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_layout(entries: u32, depth: u32, pool: *mut u32, stride: *mut u32, bytes: *mut u64) -> u8 {
    let Some(p) = entries.checked_add(64).filter(|p| entries != 0 && *p < u32::MAX) else { return 0; };
    let Some(s) = depth.checked_add(1) else { return 0; };
    let Some(b) = (p as usize).checked_mul(s as usize).and_then(|w| w.checked_mul(8)) else { return 0; };
    ptr::write(pool, p); ptr::write(stride, s); ptr::write(bytes, b as u64);
    1
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_push(h: *mut QueueStackMap, value: *const u8, flags: u64) -> i64 {
    let m = &*h;
    let Some(data) = ((m.max_entries as usize).checked_mul(m.value_size as usize)).and_then(|n| ShmView::new(m.data.cast(), n)) else { return -22; };
    let Some(state) = (Some(8)).and_then(|n| ShmView::new(m.state.cast(), n)) else { return -22; };
    let view = core_safe::QueueStackMap { is_stack: m.is_stack, value_size: m.value_size, max_entries: m.max_entries, data, state };
    if value.is_null() { return -22; }
    let value = core::slice::from_raw_parts(value, m.value_size as usize);
    core_safe::bpftime_rs_queue_stack_push(&view, value, flags)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_read(h: *mut QueueStackMap, value: *mut u8, pop: u8) -> i64 {
    let m = &*h;
    if m.value_size == 0 || m.max_entries == 0 { return -2; }
    let Some(data) = ((m.max_entries as usize).checked_mul(m.value_size as usize)).and_then(|n| ShmView::new(m.data.cast(), n)) else { return -22; };
    let Some(state) = (Some(8)).and_then(|n| ShmView::new(m.state.cast(), n)) else { return -22; };
    let view = core_safe::QueueStackMap { is_stack: m.is_stack, value_size: m.value_size, max_entries: m.max_entries, data, state };
    let value = if value.is_null() { None } else { Some(core::slice::from_raw_parts_mut(value.cast::<u8>(), m.value_size as usize)) };
    core_safe::bpftime_rs_queue_stack_read(&view, value, pop)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_lookup(h: *mut QueueStackMap) -> *mut u8 {
    let m = &*h;
    let Some(data) = ((m.max_entries as usize).checked_mul(m.value_size as usize)).and_then(|n| ShmView::new(m.data.cast(), n)) else { return ptr::null_mut(); };
    let Some(state) = (Some(8)).and_then(|n| ShmView::new(m.state.cast(), n)) else { return ptr::null_mut(); };
    let view = core_safe::QueueStackMap { is_stack: m.is_stack, value_size: m.value_size, max_entries: m.max_entries, data, state };
    core_safe::bpftime_rs_queue_stack_lookup(&view)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_current_size(h: *mut QueueStackMap) -> u64 {
    let m = &*h;
    let Some(data) = ((m.max_entries as usize).checked_mul(m.value_size as usize)).and_then(|n| ShmView::new(m.data.cast(), n)) else { return 0; };
    let Some(state) = (Some(8)).and_then(|n| ShmView::new(m.state.cast(), n)) else { return 0; };
    let view = core_safe::QueueStackMap { is_stack: m.is_stack, value_size: m.value_size, max_entries: m.max_entries, data, state };
    core_safe::bpftime_rs_queue_stack_current_size(&view)
}

#[no_mangle]
pub extern "C" fn bpftime_rs_bloom_bits_needed(entries: u32, hashes: u32) -> u64 {
    core_safe::bpftime_rs_bloom_bits_needed(entries, hashes)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_bloom_push(h: *mut BloomFilter, value: *const u8, flags: u64) -> i64 {
    let m = &*h;
    let Some(bits) = (Some((m.bit_mask as usize / 8) + 1)).and_then(|n| ShmView::new(m.bits.cast(), n)) else { return -22; };
    let view = core_safe::BloomFilter { value_size: m.value_size, nr_hashes: m.nr_hashes, seed: m.seed, bit_mask: m.bit_mask, algo: m.algo, bits };
    if value.is_null() { return -22; }
    let value = core::slice::from_raw_parts(value, m.value_size as usize);
    core_safe::bpftime_rs_bloom_push(&view, value, flags)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_bloom_peek(h: *mut BloomFilter, value: *const u8) -> i64 {
    let m = &*h;
    let Some(bits) = (Some((m.bit_mask as usize / 8) + 1)).and_then(|n| ShmView::new(m.bits.cast(), n)) else { return -22; };
    let view = core_safe::BloomFilter { value_size: m.value_size, nr_hashes: m.nr_hashes, seed: m.seed, bit_mask: m.bit_mask, algo: m.algo, bits };
    if value.is_null() { return -22; }
    let value = core::slice::from_raw_parts(value, m.value_size as usize);
    core_safe::bpftime_rs_bloom_peek(&view, value)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_init(h: *mut StackTraceMap) {
    let m = &*h;
    let Some(buckets) = ((m.max_entries as usize).checked_mul(8)).and_then(|n| ShmView::new(m.buckets.cast(), n)) else { return (); };
    let Some(slots) = ((m.pool_size as usize).checked_mul(m.stride as usize).and_then(|n| n.checked_mul(8))).and_then(|n| ShmView::new(m.slots.cast(), n)) else { return (); };
    let Some(free_head) = (Some(8)).and_then(|n| ShmView::new(m.free_head.cast(), n)) else { return (); };
    let view = core_safe::StackTraceMap { max_entries: m.max_entries, max_stack_entries: m.max_stack_entries, pool_size: m.pool_size, stride: m.stride, buckets, slots, free_head };
    core_safe::bpftime_rs_stacktrace_init(&view)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_stack_frames(frames: *const u64, count: usize) -> u64 {
    let Some(bytes) = count.checked_mul(8) else { return 0; };
    let frames = if bytes == 0 { &[] } else { core::slice::from_raw_parts(frames.cast::<u8>(), bytes) };
    core_safe::bpftime_rs_hash_stack_frames(frames, count)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_fill(h: *mut StackTraceMap, frames: *const u64, count: usize, reuse: u8, fast: u8) -> i64 {
    let m = &*h;
    let Some(buckets) = ((m.max_entries as usize).checked_mul(8)).and_then(|n| ShmView::new(m.buckets.cast(), n)) else { return -22; };
    let Some(slots) = ((m.pool_size as usize).checked_mul(m.stride as usize).and_then(|n| n.checked_mul(8))).and_then(|n| ShmView::new(m.slots.cast(), n)) else { return -22; };
    let Some(free_head) = (Some(8)).and_then(|n| ShmView::new(m.free_head.cast(), n)) else { return -22; };
    let view = core_safe::StackTraceMap { max_entries: m.max_entries, max_stack_entries: m.max_stack_entries, pool_size: m.pool_size, stride: m.stride, buckets, slots, free_head };
    let Some(bytes) = count.checked_mul(8) else { return -22; };
    let frames = if bytes == 0 { &[] } else { core::slice::from_raw_parts(frames.cast::<u8>(), bytes) };
    core_safe::bpftime_rs_stacktrace_fill(&view, frames, count, reuse, fast)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_lookup(h: *mut StackTraceMap, key: u32) -> *mut u64 {
    let m = &*h;
    let Some(buckets) = ((m.max_entries as usize).checked_mul(8)).and_then(|n| ShmView::new(m.buckets.cast(), n)) else { return ptr::null_mut(); };
    let Some(slots) = ((m.pool_size as usize).checked_mul(m.stride as usize).and_then(|n| n.checked_mul(8))).and_then(|n| ShmView::new(m.slots.cast(), n)) else { return ptr::null_mut(); };
    let Some(free_head) = (Some(8)).and_then(|n| ShmView::new(m.free_head.cast(), n)) else { return ptr::null_mut(); };
    let view = core_safe::StackTraceMap { max_entries: m.max_entries, max_stack_entries: m.max_stack_entries, pool_size: m.pool_size, stride: m.stride, buckets, slots, free_head };
    core_safe::bpftime_rs_stacktrace_lookup(&view, key)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_remove(h: *mut StackTraceMap, key: u32, out: *mut u64) -> i64 {
    let m = &*h;
    let Some(buckets) = ((m.max_entries as usize).checked_mul(8)).and_then(|n| ShmView::new(m.buckets.cast(), n)) else { return -22; };
    let Some(slots) = ((m.pool_size as usize).checked_mul(m.stride as usize).and_then(|n| n.checked_mul(8))).and_then(|n| ShmView::new(m.slots.cast(), n)) else { return -22; };
    let Some(free_head) = (Some(8)).and_then(|n| ShmView::new(m.free_head.cast(), n)) else { return -22; };
    let view = core_safe::StackTraceMap { max_entries: m.max_entries, max_stack_entries: m.max_stack_entries, pool_size: m.pool_size, stride: m.stride, buckets, slots, free_head };
    let out = if out.is_null() { None } else { Some(core::slice::from_raw_parts_mut(out.cast::<u8>(), (m.max_stack_entries as usize) * 8)) };
    core_safe::bpftime_rs_stacktrace_remove(&view, key, out)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_next_key(h: *mut StackTraceMap, key: *const u32, next: *mut u32) -> i64 {
    let m = &*h;
    let Some(buckets) = ((m.max_entries as usize).checked_mul(8)).and_then(|n| ShmView::new(m.buckets.cast(), n)) else { return -22; };
    let Some(slots) = ((m.pool_size as usize).checked_mul(m.stride as usize).and_then(|n| n.checked_mul(8))).and_then(|n| ShmView::new(m.slots.cast(), n)) else { return -22; };
    let Some(free_head) = (Some(8)).and_then(|n| ShmView::new(m.free_head.cast(), n)) else { return -22; };
    let view = core_safe::StackTraceMap { max_entries: m.max_entries, max_stack_entries: m.max_stack_entries, pool_size: m.pool_size, stride: m.stride, buckets, slots, free_head };
    let key = if key.is_null() { None } else { Some(ptr::read_unaligned(key)) };
    if next.is_null() { return -22; }
    let mut result = 0;
    let rc = core_safe::bpftime_rs_stacktrace_next_key(&view, key, &mut result);
    if rc == 0 { ptr::write_unaligned(next, result); }
    rc
}
