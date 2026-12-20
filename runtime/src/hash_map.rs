//! Fixed-slot chains: callers hold the bucket stripe for writes.
//! Geometry is immutable; mutable control uses atomics and shared bytes use raw pointers.
#![allow(deprecated)]
use core::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};

use crate::shm_atomic::{align_up, atomic_cmp_bytes, atomic_load_bytes, atomic_zero_bytes};
const EINVAL: i64 = 22;
const ENOENT: i64 = 2;
const EEXIST: i64 = 17;
const E2BIG: i64 = 7;
const ENOMEM: i64 = 12;
const EAGAIN: i64 = 11;

const SLOT_FREE: u32 = 0;
const SLOT_FILLED: u32 = 1;
const SLOT_WRITING: u32 = 2;
const END_IDX: u32 = u32::MAX;

const TAG_INC: u64 = 1u64 << 32;
const TAG_MASK: u64 = !0xFFFF_FFFFu64;
const NUM_LOCK_STRIPES: u32 = 64;

#[repr(C)]
struct Bucket {
    head_idx: AtomicU32,
    del_gen: AtomicU32,
}

#[repr(C)]
struct Slot {
    state: AtomicU32,
    next_idx: AtomicU32,
}
#[repr(C)]
pub struct Map {
    key_size: u32,
    value_size: u32,
    num_buckets: u32,
    max_elements: u32,
    lru: u32,
    slots_offset: usize,
    val_offset: usize,
    elem_stride: usize,
    count: AtomicUsize,
    alloc_cursor: AtomicUsize,
    free_head: AtomicU64,
}

pub fn next_pow2(n: usize) -> usize {
    n.checked_next_power_of_two().unwrap_or(1usize << (usize::BITS - 1))
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
#[forbid(unsafe_code)]
mod core_safe {
use super::*;
use crate::shm_atomic::{ShmView, ShmStrided};
#[inline(always)]
pub(super) fn hash_bytes(src: &[u8]) -> u64 {
    src.chunks(8).fold(0x9e37_79b9_7f4a_7c15u64 ^ src.len() as u64, |h, chunk| {
        let mut word = [0; 8];
        for (d, s) in word.iter_mut().zip(chunk) { *d = *s; }
        mix64(h ^ u64::from_ne_bytes(word))
    })
}
pub(super) struct Hash<'a> {
    pub(super) h: &'a Map,
    pub(super) buckets: &'a [Bucket],
    pub(super) slots: ShmStrided<'a, Slot>,
    pub(super) meta: &'a [AtomicU64],
    pub(super) data: ShmView,
}
impl core::ops::Deref for Hash<'_> {
    type Target = Map;
    fn deref(&self) -> &Map { self.h }
}
macro_rules! bucket {
    ($h:expr, $b:expr, $error:expr) => { match $h.buckets.get($b) { Some(b) => b, None => return $error } };
}
macro_rules! slot {
    ($h:expr, $i:expr, $error:expr) => { match $h.slots.get($i as usize) { Some(s) => s, None => return $error } };
}
impl Hash<'_> {
    #[inline(always)]
    fn part(&self, i: u32, off: usize, size: usize) -> Option<ShmView> {
        if i >= self.max_elements { return None; }
        self.data.subview((i as usize).wrapping_mul(self.elem_stride).wrapping_add(off), size)
    }
    #[inline(always)]
    fn key_of(&self, i: u32) -> Option<ShmView> { self.part(i, core::mem::size_of::<Slot>(), self.key_size as usize) }
    #[inline(always)]
    fn value_of(&self, i: u32) -> Option<ShmView> { self.part(i, self.val_offset, self.value_size as usize) }
    #[inline(always)]
    fn load_state(&self, i: u32) -> u32 {
        self.slots.get(i as usize).map_or(SLOT_FREE, |s| s.state.load(Acquire))
    }

    #[inline(always)]
    fn store_state(&self, i: u32, s: u32) {
        if let Some(slot) = self.slots.get(i as usize) { slot.state.store(s, Release); }
    }

    fn touch(&self, i: u32) {
        if self.lru == 0 {
            return;
        }
        if let Some(r) = self.meta.get(1 + i as usize) {
            if r.load(Relaxed) == 0 { r.store(1, Relaxed); }
        }
    }

    #[inline(always)]
    fn bucket_index(&self, key: &[u8]) -> usize {
        let nb = self.num_buckets as usize;
        hash_bytes(key) as usize & (nb - 1)
    }
    fn alloc_slot(&self) -> Option<(u32, u32)> {
        let max = self.max_elements as usize;
        if let Ok(idx) = self
            .alloc_cursor
            .fetch_update(AcqRel, Acquire, |cur| (cur < max).then(|| cur + 1))
        {
            self.store_state(idx as u32, (1 << 2) | SLOT_WRITING);
            return Some((idx as u32, 1));
        }
        let free = &self.free_head;
        let mut head = free.load(Acquire);
        while (head as u32) != END_IDX {
            let idx = head as u32;
            let nxt = slot!(self, idx, None).next_idx.load(Relaxed);
            let next_head = (head & TAG_MASK).wrapping_add(TAG_INC) | nxt as u64;
            match free.compare_exchange_weak(head, next_head, AcqRel, Acquire) {
                Ok(_) => {
                    let gen = (self.load_state(idx) >> 2).wrapping_add(1);
                    self.store_state(idx, (gen << 2) | SLOT_WRITING);
                    return Some((idx, gen));
                }
                Err(actual) => head = actual,
            }
        }
        None
    }

    fn free_slot(&self, idx: u32) {
        let free = &self.free_head;
        let next_ptr = &slot!(self, idx, ()).next_idx;
        let mut head = free.load(Relaxed);
        loop {
            next_ptr.store(head as u32, Release);
            let next_head = (head & TAG_MASK).wrapping_add(TAG_INC) | idx as u64;
            match free.compare_exchange_weak(head, next_head, Release, Relaxed) {
                Ok(_) => return,
                Err(actual) => head = actual,
            }
        }
    }
    fn find_locked(&self, key: &[u8]) -> (u32, u32) {
        let mut prev = END_IDX;
        let mut idx = bucket!(self, self.bucket_index(key), (END_IDX, END_IDX)).head_idx.load(Relaxed);
        while idx < self.max_elements {
            if self.key_of(idx).is_some_and(|v| v.eq_bytes(key)) {
                break;
            }
            prev = idx;
            idx = slot!(self, idx, (END_IDX, END_IDX)).next_idx.load(Relaxed);
        }
        (prev, idx)
    }

    fn unlink_slot(&self, b: usize, prev: u32, idx: u32, value_out: Option<&mut [u8]>) -> i64 {
        let bh = bucket!(self, b, -EINVAL);
        let next = slot!(self, idx, -EINVAL).next_idx.load(Relaxed);
        if let Some(dst) = value_out {
            if let Some(src) = self.value_of(idx) { src.read_bytes(0, dst); }
        }
        let link = if prev == END_IDX {
            &bh.head_idx
        } else {
            &slot!(self, prev, -EINVAL).next_idx
        };
        link.store(next, Release);
        bh.del_gen.fetch_add(1, Release);
        let new_gen = (self.load_state(idx) >> 2).wrapping_add(1);
        self.store_state(idx, (new_gen << 2) | SLOT_FREE);
        self.free_slot(idx);
        self.count.fetch_sub(1, AcqRel);
        0
    }
    pub(super) fn find_slot(&self, key: &[u8], mut value_out: Option<&mut [u8]>) -> u32 {
        let max = self.max_elements;
        if max == 0 {
            return END_IDX;
        }
        let bh = bucket!(self, self.bucket_index(key), END_IDX);
        loop {
            let d1 = bh.del_gen.load(Acquire);
            let mut idx = bh.head_idx.load(Acquire);
            let mut steps = 0usize;
            let mut restart = false;
            while idx != END_IDX && idx < max && steps < max as usize {
                steps += 1;
                let s1 = self.load_state(idx);
                if s1 & 3 != SLOT_FILLED {
                    restart = true;
                    break;
                }
                let eq = self.key_of(idx).is_some_and(|v| v.eq_bytes(key));
                if eq { if let (Some(src), Some(dst)) = (self.value_of(idx), value_out.as_deref_mut()) { src.read_bytes(0, dst); } }
                let nxt = slot!(self, idx, END_IDX).next_idx.load(Acquire);
                fence(Acquire);
                if s1 != self.load_state(idx) {
                    restart = true;
                    break;
                }
                if eq {
                    return idx;
                }
                idx = nxt;
            }
            fence(Acquire);
            if !restart && d1 == bh.del_gen.load(Relaxed) {
                return END_IDX;
            }
        }
    }
}
impl Hash<'_> {
    fn hash_shared(&self, idx: u32) -> u64 {
        let Some(src) = self.key_of(idx) else { return 0; };
        let len = self.key_size as usize;
        let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ len as u64;
        for off in (0..len).step_by(8) {
            let mut word = [0; 8];
            if let Some(dst) = word.get_mut(..(len - off).min(8)) { src.read_bytes(off, dst); }
            h = mix64(h ^ u64::from_ne_bytes(word));
        }
        h
    }
    pub(super) fn value_ptr(&self, idx: u32) -> *mut u8 {
        self.value_of(idx).and_then(|v| v.ptr(0, 0)).unwrap_or(core::ptr::null_mut())
    }
    pub(super) fn touch_slot(&self, idx: u32) { self.touch(idx); }
    pub(super) fn next_key(&self, found: u32, mut copy: impl FnMut(ShmView) -> bool) -> i32 {
        let first = if found < self.max_elements { found as usize + 1 } else { 0 };
        for i in first..self.max_elements as usize {
            let idx = i as u32;
            let mut s1 = self.load_state(idx);
            while s1 & 3 == SLOT_FILLED {
                let Some(key) = self.key_of(idx) else { return -EINVAL as i32; };
                let same = copy(key);
                fence(Acquire);
                let s2 = self.load_state(idx);
                if s1 != s2 { s1 = s2; continue; }
                if same { break; }
                return 0;
            }
        }
        -ENOENT as i32
    }
pub(super) fn upsert(&self, key: &[u8], value: &[u8], flags: u64, slice_offset: usize) -> i64 {
    let slice_size = value.len();
    let this = self;
        let value_size = this.value_size as usize;
    let Some(end) = slice_offset.checked_add(slice_size) else {
        return -EINVAL;
    };
    if end > value_size {
        return -EINVAL;
    }
    let max = this.max_elements;
    let bh = bucket!(this, this.bucket_index(key), -EINVAL);
    let head = bh.head_idx.load(Relaxed);
    let (_, idx) = this.find_locked(key);
    if idx < max {
        if flags == 1 {
            return -EEXIST;
        }
        if let Some(dst) = this.value_of(idx) { dst.write_bytes(slice_offset, value); }
        this.touch(idx);
        return 0;
    }
    if flags == 2 {
        return -ENOENT;
    }
    let Some((claim, gen)) = this.alloc_slot() else {
        return -E2BIG;
    };
    this.count.fetch_add(1, AcqRel);
    let vp = this.value_of(claim);
    if slice_size < value_size {
        if let Some(dst) = &vp { dst.zero_bytes(); }
    }
    if let Some(dst) = this.key_of(claim) { dst.write_bytes(0, key); }
    if let Some(dst) = vp { dst.write_bytes(slice_offset, value); }
    slot!(this, claim, -EINVAL).next_idx.store(head, Relaxed);
    if this.lru != 0 {
        if let Some(w) = this.meta.get(1 + claim as usize) { w.store(0, Relaxed); }
    }
    this.store_state(claim, (gen.wrapping_add(1) << 2) | SLOT_FILLED);
    bh.head_idx.store(claim, Release);
    0
}
pub(super) fn erase(&self, key: &[u8], value_out: Option<&mut [u8]>) -> i64 {
    let this = self;
    let b = this.bucket_index(key);
    let (prev, idx) = this.find_locked(key);
    if idx >= this.max_elements {
        return -ENOENT;
    }
    this.unlink_slot(b, prev, idx, value_out)
}
pub(super) fn evict_prepare(&self, out: &mut [u32; 4]) -> i64 {
    let this = self;
    let n = this.max_elements as usize;
    if n == 0 {
        return -ENOMEM;
    }
    let Some(meta) = this.meta.get(0) else { return -ENOMEM; };
    let start = meta.fetch_add(1, Relaxed);
    for scanned in 0..2 * n {
        let i = (start as usize).wrapping_add(scanned) % n;
        let state = this.load_state(i as u32);
        if state & 3 != SLOT_FILLED {
            continue;
        }
        let Some(reference) = this.meta.get(1 + i) else { return -ENOMEM; };
        if scanned < n && reference.swap(0, Relaxed) != 0 {
            continue;
        }
        let b = this.hash_shared(i as u32) as u32 & (this.num_buckets - 1);
        if scanned > 0 {
            meta.store(start.wrapping_add(scanned as u64 + 1), Relaxed);
        }
        out[0] = b % NUM_LOCK_STRIPES;
        out[1] = i as u32;
        out[2] = state;
        out[3] = b;
        return 0;
    }
    -ENOMEM
}
pub(super) fn evict_commit(&self, victim: u32, generation: u32, bucket: u32) -> i64 {
    let this = self;
    if this.load_state(victim) != generation {
        return -EAGAIN;
    }
    let max = this.max_elements;
    let bh = bucket!(this, bucket as usize, -EINVAL);
    let mut prev = END_IDX;
    let mut idx = bh.head_idx.load(Relaxed);
    while idx != END_IDX && idx < max {
        if idx == victim {
            return this.unlink_slot(bucket as usize, prev, idx, None);
        }
        prev = idx;
        idx = slot!(this, idx, -EINVAL).next_idx.load(Relaxed);
    }
    -EAGAIN
}
 }
}
use core_safe::*;
impl Map {
    #[inline(always)]
    unsafe fn view(&self) -> Option<Hash<'_>> {
        use crate::shm_atomic::{ShmView, ShmStrided};
        let base = self as *const Self as *mut u8;
        let meta_off = self.slots_offset.wrapping_add((self.max_elements as usize).wrapping_mul(self.elem_stride));
        let meta_len = if self.lru == 0 { 0 } else { self.max_elements as usize + 1 };
        Some(Hash {
            h: self,
            buckets: core::slice::from_raw_parts(base.add(core::mem::size_of::<Map>()).cast(), self.num_buckets as usize),
            slots: ShmStrided::from_validated(base.add(self.slots_offset), self.max_elements as usize, self.elem_stride),
            meta: core::slice::from_raw_parts(base.add(meta_off).cast(), meta_len),
            data: ShmView::from_validated(base.add(self.slots_offset), meta_off.wrapping_sub(self.slots_offset).wrapping_add(meta_len.wrapping_mul(8))),
        })
    }
}
// Geometry is validated once at creation, then immutable in shared memory.
fn layout(n: usize, k: usize, v: usize, lru: u32) -> Option<(Map, usize)> {
    if n > u32::MAX as usize / 2 || k > u32::MAX as usize || v > u32::MAX as usize {
        return None;
    }
    let buckets = next_pow2(n);
    let val_offset = 8usize.checked_add(align_up(k, 8)?)?;
    let elem_stride = val_offset.checked_add(align_up(v, 8)?)?;
    let slots_offset = core::mem::size_of::<Map>().checked_add(buckets.checked_mul(8)?)?;
    let total = slots_offset
        .checked_add(n.checked_mul(elem_stride)?)?
        .checked_add(if lru != 0 { n.checked_add(1)?.checked_mul(8)? } else { 0 })?;
    Some((
        Map {
            key_size: k as u32,
            value_size: v as u32,
            num_buckets: buckets as u32,
            max_elements: n as u32,
            lru,
            slots_offset,
            val_offset,
            elem_stride,
            count: AtomicUsize::new(0),
            alloc_cursor: AtomicUsize::new(0),
            free_head: AtomicU64::new(END_IDX as u64),
        },
        total,
    ))
}
#[no_mangle]
pub extern "C" fn bpftime_rs_hash_required_size(n: usize, k: usize, v: usize, lru: u32) -> usize {
    layout(n, k, v, lru).map_or(0, |(_, size)| size)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_init(
    base: *mut u8,
    size: usize,
    n: usize,
    k: usize,
    v: usize,
    lru: u32,
) -> i32 {
    let Some((map, total)) = layout(n, k, v, lru) else {
        return -EINVAL as i32;
    };
    if base.is_null() || size < total {
        return -EINVAL as i32;
    }
    atomic_zero_bytes(base, total);
    base.cast::<Map>().write(map);
    let map = &*base.cast::<Map>();
    let Some(view) = map.view() else { return -EINVAL as i32; };
    for b in 0..map.num_buckets {
        if let Some(bucket) = view.buckets.get(b as usize) { bucket.head_idx.store(END_IDX, Relaxed); }
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_count(base: *mut u8) -> u64 {
    let map = &*(base as *const Map);
    map.count.load(Acquire) as u64
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_lookup_ptr(
    base: *mut u8,
    key: *const u8,
    value_out: *mut u8,
    mark_used: u32,
) -> *mut u8 {
    if key.is_null() {
        return core::ptr::null_mut();
    }
    let map = &*(base as *const Map);
    let Some(view) = map.view() else { return core::ptr::null_mut(); };
    let out = if value_out.is_null() { None } else { Some(core::slice::from_raw_parts_mut(value_out, map.value_size as usize)) };
    let idx = view.find_slot(core::slice::from_raw_parts(key, map.key_size as usize), out);
    if idx >= map.max_elements {
        return core::ptr::null_mut();
    }
    if mark_used != 0 {
        view.touch_slot(idx);
    }
    view.value_ptr(idx)
}

#[no_mangle]
pub extern "C" fn bpftime_rs_hash_next_pow2(n: usize) -> usize {
    next_pow2(n)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_hash(key: *const u8, key_size: usize) -> u64 {
    if key.is_null() {
        return 0;
    }
    hash_bytes(core::slice::from_raw_parts(key, key_size))
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_upsert(
    base: *mut u8,
    key: *const u8,
    value: *const u8,
    flags: u64,
    slice_offset: usize,
    slice_size: usize,
) -> i64 {
    let h = &*base.cast::<Map>();
    let Some(view) = h.view() else { return -EINVAL; };
    if key.is_null() || value.is_null() { return -EINVAL; }
    view.upsert(core::slice::from_raw_parts(key, h.key_size as usize), core::slice::from_raw_parts(value, slice_size), flags, slice_offset)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_erase(
    base: *mut u8,
    key: *const u8,
    value_out: *mut u8,
    copy_bytes: usize,
) -> i64 {
    let h = &*base.cast::<Map>();
    let Some(view) = h.view() else { return -EINVAL; };
    if key.is_null() { return -ENOENT; }
    let size = if copy_bytes == 0 || copy_bytes > h.value_size as usize { h.value_size as usize } else { copy_bytes };
    let out = if value_out.is_null() { None } else { Some(core::slice::from_raw_parts_mut(value_out, size)) };
    view.erase(core::slice::from_raw_parts(key, h.key_size as usize), out)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_evict_prepare(base: *mut u8, out: *mut u32) -> i64 {
    let h = &*base.cast::<Map>();
    let Some(view) = h.view() else { return -EINVAL; };
    view.evict_prepare(&mut *out.cast::<[u32; 4]>())
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_evict_commit(base: *mut u8, victim: u32, generation: u32, bucket: u32) -> i64 {
    let h = &*base.cast::<Map>();
    let Some(view) = h.view() else { return -EINVAL; };
    view.evict_commit(victim, generation, bucket)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_get_next_key(
    base: *mut u8,
    key: *const u8,
    next_key: *mut u8,
    tmp: *mut u8,
    tmp_cap: usize,
) -> i32 {
    let this = &*base.cast::<Map>();
    if next_key.is_null() { return -EINVAL as i32; }
    let Some(view) = this.view() else { return -EINVAL as i32; };
    let size = this.key_size as usize;
    let out = if size <= tmp_cap { tmp } else { next_key };
    let found = if key.is_null() { END_IDX } else {
        view.find_slot(core::slice::from_raw_parts(key, size), None)
    };
    let rc = view.next_key(found, |src| {
        // Keep local pointer aliasing at the ABI boundary, including in-place iteration.
        atomic_load_bytes(src.ptr(0, size).unwrap_or(core::ptr::null_mut()), out, size);
        !key.is_null() && !core::ptr::eq(out, key) && atomic_cmp_bytes(out, key, size)
    });
    if rc == 0 && out != next_key { atomic_load_bytes(out, next_key, size); }
    rc
}

#[no_mangle]
pub extern "C" fn bpftime_rs_hash_next_prime(mut n: usize) -> usize {
    n = n.max(2);
    loop {
        let mut d = 2;
        while d <= n / d && n % d != 0 {
            d += 1;
        }
        if d > n / d {
            return n;
        }
        let Some(next) = n.checked_add(1) else {
            return n;
        };
        n = next;
    }
}
