//! Algorithms over caller-owned, preallocated shared memory. FFI descriptors
//! must point to valid geometry and aligned buffers; queue calls hold the
//! existing robust mutex. Frame inputs may be unaligned. No pointers persist.
use core::{ptr, sync::atomic::{AtomicU64, AtomicU8, Ordering::*}};
const EMPTY: u32 = u32::MAX;
#[repr(C)]
pub struct QueueStackMap {
    is_stack: u8,
    value_size: u32,
    max_entries: u32,
    data: *mut u8,
    state: *mut u64,
}
impl QueueStackMap {
    unsafe fn state(&self) -> &AtomicU64 { AtomicU64::from_ptr(self.state) }
    fn index(&self, head: u32, offset: u32) -> u32 {
        (head as u64 + offset as u64).checked_rem(self.max_entries as u64).unwrap_or(0) as u32
    }
    unsafe fn slot(&self, index: u32) -> *mut u8 {
        self.data.add(index as usize * self.value_size as usize)
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_push(h: *mut QueueStackMap, value: *const u8, flags: u64) -> i64 {
    let m = &*h;
    if value.is_null() || m.value_size == 0 || m.max_entries == 0 || (flags != 0 && flags != 2) { return -22; }
    let s = m.state().load(Acquire);
    let (head, count) = (s as u32, (s >> 32) as u32);
    let (slot, next, size) = if count == m.max_entries {
        if flags != 2 { return -7; }
        (head, m.index(head, 1), count)
    } else { (m.index(head, count), head, count + 1) };
    ptr::copy_nonoverlapping(value, m.slot(slot), m.value_size as usize);
    m.state().store((size as u64) << 32 | next as u64, Release);
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_read(h: *mut QueueStackMap, value: *mut u8, pop: u8) -> i64 {
    let m = &*h;
    if m.value_size == 0 || m.max_entries == 0 { return -2; }
    let s = m.state().load(Acquire);
    let (head, count) = (s as u32, (s >> 32) as u32);
    if count == 0 { return -2; }
    let slot = if m.is_stack == 0 { head } else { m.index(head, count - 1) };
    if !value.is_null() { ptr::copy_nonoverlapping(m.slot(slot), value, m.value_size as usize); }
    if pop != 0 {
        let next = if m.is_stack == 0 { m.index(head, 1) } else { head };
        m.state().store(((count - 1) as u64) << 32 | next as u64, Release);
    }
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_lookup(h: *mut QueueStackMap) -> *mut u8 {
    let m = &*h;
    let s = m.state().load(Acquire);
    let count = (s >> 32) as u32;
    if count == 0 || m.max_entries == 0 { return ptr::null_mut(); }
    let slot = if m.is_stack == 0 { s as u32 } else { m.index(s as u32, count - 1) };
    m.slot(slot)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_queue_stack_current_size(h: *mut QueueStackMap) -> u64 {
    (*h).state().load(Acquire) >> 32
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
// Jenkins lookup3: assemble the tail once instead of duplicating all 12 cases.
unsafe fn jhash(mut key: *const u8, len: u32, seed: u32) -> u32 {
    let mut a = 0xdeadbeefu32.wrapping_add(len).wrapping_add(seed);
    let (mut b, mut c, mut left) = (a, a, len);
    while left > 12 {
        a = a.wrapping_add(u32::from_le(ptr::read_unaligned(key.cast())));
        b = b.wrapping_add(u32::from_le(ptr::read_unaligned(key.add(4).cast())));
        c = c.wrapping_add(u32::from_le(ptr::read_unaligned(key.add(8).cast())));
        a = a.wrapping_sub(c) ^ c.rotate_left(4); c = c.wrapping_add(b);
        b = b.wrapping_sub(a) ^ a.rotate_left(6); a = a.wrapping_add(c);
        c = c.wrapping_sub(b) ^ b.rotate_left(8); b = b.wrapping_add(a);
        a = a.wrapping_sub(c) ^ c.rotate_left(16); c = c.wrapping_add(b);
        b = b.wrapping_sub(a) ^ a.rotate_left(19); a = a.wrapping_add(c);
        c = c.wrapping_sub(b) ^ b.rotate_left(4); b = b.wrapping_add(a);
        left -= 12;
        key = key.add(12);
    }
    if left == 0 { return c; }
    for i in 0..left {
        let byte = (*key.add(i as usize) as u32) << ((i % 4) * 8);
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
#[no_mangle]
pub extern "C" fn bpftime_rs_bloom_bits_needed(entries: u32, hashes: u32) -> u64 {
    ((entries as u64 * hashes as u64).saturating_mul(7) / 5).clamp(64, 1 << 31).next_power_of_two()
}
impl BloomFilter {
    unsafe fn apply(&self, value: *const u8, push: bool) -> i64 {
        if value.is_null() || self.value_size == 0 || self.nr_hashes == 0 { return -22; }
        for i in 0..self.nr_hashes {
            let hash = if self.algo != 0 { jhash(value, self.value_size, self.seed.wrapping_add(i)) } else {
                let mut h = self.seed.wrapping_add(i.wrapping_mul(0x9e3779b9));
                for j in 0..self.value_size { h = h.wrapping_mul(33).wrapping_add(*value.add(j as usize) as u32); }
                h = (h ^ (h >> 16)).wrapping_mul(0x85ebca6b);
                h = (h ^ (h >> 13)).wrapping_mul(0xc2b2ae35);
                h ^ (h >> 16)
            } & self.bit_mask;
            let byte = AtomicU8::from_ptr(self.bits.add((hash >> 3) as usize));
            let bit = 1 << (hash & 7);
            if push { byte.fetch_or(bit, Release); } else if byte.load(Acquire) & bit == 0 { return -2; }
        }
        0
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_bloom_push(h: *mut BloomFilter, value: *const u8, flags: u64) -> i64 {
    if flags != 0 { return -22; }
    (*h).apply(value, true)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_bloom_peek(h: *mut BloomFilter, value: *const u8) -> i64 {
    (*h).apply(value, false)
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
impl StackTraceMap {
    unsafe fn slot(&self, i: u32) -> *mut u64 { self.slots.add(i as usize * self.stride as usize) }
    unsafe fn bucket(&self, i: u32) -> &AtomicU64 { AtomicU64::from_ptr(self.buckets.add(i as usize)) }
    // An ABA tag protects free-list publication; slots are never unmapped.
    unsafe fn transfer(&self, returned: Option<u32>) -> u32 {
        let head = AtomicU64::from_ptr(self.free_head);
        let mut old = head.load(Acquire);
        loop {
            let index = old as u32;
            let next = if let Some(i) = returned {
                AtomicU64::from_ptr(self.slot(i)).store(index as u64, Relaxed);
                i
            } else {
                if index == EMPTY { return EMPTY; }
                AtomicU64::from_ptr(self.slot(index)).load(Relaxed) as u32
            };
            let tagged = (old & 0xffffffff00000000).wrapping_add(1 << 32) | next as u64;
            match head.compare_exchange_weak(old, tagged, AcqRel, Acquire) {
                Ok(_) => return index,
                Err(current) => old = current,
            }
        }
    }
    unsafe fn equal(&self, i: u32, n: u32, frames: *const u64, by_hash: bool) -> bool {
        if by_hash { return true; }
        let slot = self.slot(i);
        AtomicU64::from_ptr(slot).load(Relaxed) as u32 == n && (0..n as usize).all(|j| {
            AtomicU64::from_ptr(slot.add(j + 1)).load(Acquire) == ptr::read_unaligned(frames.add(j))
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_layout(entries: u32, depth: u32, pool: *mut u32, stride: *mut u32, bytes: *mut u64) -> u8 {
    let Some(p) = entries.checked_add(64).filter(|p| entries != 0 && *p < EMPTY) else { return 0; };
    let Some(s) = depth.checked_add(1) else { return 0; };
    let Some(b) = (p as usize).checked_mul(s as usize).and_then(|w| w.checked_mul(8)) else { return 0; };
    ptr::write(pool, p); ptr::write(stride, s); ptr::write(bytes, b as u64);
    1
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_init(h: *mut StackTraceMap) {
    let m = &*h;
    for i in 0..m.max_entries { m.bucket(i).store(EMPTY as u64, Relaxed); }
    for i in 0..m.pool_size {
        let next = if i + 1 < m.pool_size { i + 1 } else { EMPTY };
        AtomicU64::from_ptr(m.slot(i)).store(next as u64, Relaxed);
    }
    AtomicU64::from_ptr(m.free_head).store(0, Relaxed);
}
fn combine(seed: u64, value: u64) -> u64 {
    seed ^ value.wrapping_add(0x9e3779b97f4a7c15).wrapping_add(seed << 6).wrapping_add(seed >> 2)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_stack_frames(frames: *const u64, count: usize) -> u64 {
    (0..count).fold(combine(0, count as u64), |seed, i| combine(seed, ptr::read_unaligned(frames.add(i))))
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_fill(h: *mut StackTraceMap, frames: *const u64, count: usize, reuse: u8, fast: u8) -> i64 {
    let m = &*h;
    if m.max_entries == 0 { return -22; }
    let n = count.min(m.max_stack_entries as usize) as u32;
    let id = bpftime_rs_hash_stack_frames(frames, count).checked_rem(m.max_entries as u64).unwrap_or(0) as u32;
    let bucket = m.bucket(id);
    let current = bucket.load(Acquire) as u32;
    if current != EMPTY {
        if m.equal(current, n, frames, fast != 0) { return id as i64; }
        if reuse == 0 { return -17; }
    }
    let index = m.transfer(None);
    if index == EMPTY { return -7; }
    let slot = m.slot(index);
    AtomicU64::from_ptr(slot).store(n as u64, Relaxed);
    for i in 0..m.max_stack_entries as usize {
        let value = if i < n as usize { ptr::read_unaligned(frames.add(i)) } else { 0 };
        AtomicU64::from_ptr(slot.add(i + 1)).store(value, Relaxed);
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
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_lookup(h: *mut StackTraceMap, key: u32) -> *mut u64 {
    let m = &*h;
    if key >= m.max_entries { return ptr::null_mut(); }
    let index = m.bucket(key).load(Acquire) as u32;
    if index == EMPTY { ptr::null_mut() } else { m.slot(index).add(1) }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_remove(h: *mut StackTraceMap, key: u32, out: *mut u64) -> i64 {
    let m = &*h;
    if key >= m.max_entries { return -2; }
    let index = m.bucket(key).swap(EMPTY as u64, AcqRel) as u32;
    if index == EMPTY { return -2; }
    if !out.is_null() {
        for i in 0..m.max_stack_entries as usize {
            ptr::write_unaligned(out.add(i), AtomicU64::from_ptr(m.slot(index).add(i + 1)).load(Acquire));
        }
    }
    m.transfer(Some(index));
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_stacktrace_next_key(h: *mut StackTraceMap, key: *const u32, next: *mut u32) -> i64 {
    let m = &*h;
    if next.is_null() { return -22; }
    let start = if key.is_null() { 0 } else {
        let k = ptr::read_unaligned(key);
        if k >= m.max_entries { return -2; }
        k + 1
    };
    for i in start..m.max_entries {
        if m.bucket(i).load(Acquire) != EMPTY as u64 { ptr::write_unaligned(next, i); return 0; }
    }
    -2
}
