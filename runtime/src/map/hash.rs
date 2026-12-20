//! Fixed-slot chains. Writers take only the affected bucket stripe.
//! Geometry is immutable; mutable control uses atomics and shared bytes use raw pointers.
#![allow(deprecated)]
use core::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};

use crate::sys::{
    align_up, atom64, atomic_cmp_bytes, atomic_load_bytes, atomic_store_bytes, atomic_zero_bytes,
    offset, E2BIG, EAGAIN, EEXIST, EINVAL, ENOENT, ENOMEM,
};
const SLOT_FREE: u32 = 0;
const SLOT_FILLED: u32 = 1;
const SLOT_WRITING: u32 = 2;
const END_IDX: u32 = u32::MAX;

const TAG_INC: u64 = 1u64 << 32;
const TAG_MASK: u64 = !0xFFFF_FFFFu64;
type Stripes = [crate::shm::lock::ShmLock; 64]; // hash_map_impl::locks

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
pub(crate) struct Map {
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

#[forbid(unsafe_code)]
pub(crate) fn next_pow2(n: usize) -> usize {
    n.checked_next_power_of_two()
        .unwrap_or(1usize << (usize::BITS - 1))
}

#[forbid(unsafe_code)]
#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
#[inline(always)]
unsafe fn hash_bytes<const ATOMIC: bool>(src: *const u8, len: usize) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ len as u64;
    let mut off = 0;
    while off < len {
        let count = (len - off).min(8);
        let mut word = 0u64;
        if ATOMIC {
            atomic_load_bytes(src.add(off), &mut word as *mut u64 as *mut u8, count);
        } else {
            core::ptr::copy_nonoverlapping(src.add(off), &mut word as *mut u64 as *mut u8, count);
        }
        h = mix64(h ^ word);
        off += count;
    }
    h
}

// Constant widths fold integer keys into a single load.
#[inline]
#[forbid(unsafe_code)]
pub(crate) fn hash(size: usize, read: impl FnOnce(usize) -> u64) -> u64 {
    match size {
        4 => read(4),
        8 => read(8),
        _ => read(size),
    }
}
#[inline(always)]
pub(crate) unsafe fn read(key: *const u8, n: usize) -> u64 {
    if key.is_null() {
        0
    } else {
        hash_bytes::<false>(key, n)
    }
}
#[forbid(unsafe_code)]
impl Map {
    fn slot_raw(&self, i: u32) -> *mut u8 {
        offset(self, self.slots_offset + i as usize * self.elem_stride)
    }

    fn key_of(&self, i: u32) -> *mut u8 {
        self.slot_raw(i).wrapping_add(core::mem::size_of::<Slot>())
    }

    fn value_of(&self, i: u32) -> *mut u8 {
        self.slot_raw(i).wrapping_add(self.val_offset)
    }

    fn lru_meta(&self) -> *mut u64 {
        self.slot_raw(self.max_elements).cast()
    }
}

impl Map {
    unsafe fn bucket(&self, b: usize) -> &Bucket {
        &*offset(self, core::mem::size_of::<Map>())
            .cast::<Bucket>()
            .add(b)
    }

    unsafe fn slot(&self, i: u32) -> &Slot {
        &*self.slot_raw(i).cast()
    }

    unsafe fn load_state(&self, i: u32) -> u32 {
        self.slot(i).state.load(Acquire)
    }

    unsafe fn store_state(&self, i: u32, s: u32) {
        self.slot(i).state.store(s, Release);
    }

    unsafe fn touch(&self, i: u32) {
        if self.lru == 0 {
            return;
        }
        let r = self.lru_meta().wrapping_add(1 + i as usize);
        if atom64(r).load(Relaxed) == 0 {
            atom64(r).store(1, Relaxed);
        }
    }

    unsafe fn bucket_index(&self, key: *const u8) -> usize {
        let key_size = self.key_size as usize;
        let nb = self.num_buckets as usize;
        hash(key_size, |n| read(key, n)) as usize & (nb - 1)
    }
    unsafe fn alloc_slot(&self) -> Option<(u32, u32)> {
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
            let nxt = self.slot(idx).next_idx.load(Relaxed);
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

    unsafe fn free_slot(&self, idx: u32) {
        let free = &self.free_head;
        let next_ptr = &self.slot(idx).next_idx;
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
    // Aligned integer keys use the same atomic widths as the shared byte copy.
    #[inline]
    unsafe fn matches(&self, idx: u32, key: *const u8) -> bool {
        let p = self.key_of(idx);
        match self.key_size {
            4 => atomic_cmp_bytes(p, key, 4),
            8 => atomic_cmp_bytes(p, key, 8),
            n => atomic_cmp_bytes(p, key, n as usize),
        }
    }
    unsafe fn find_locked(&self, b: usize, key: *const u8) -> (u32, u32) {
        let mut prev = END_IDX;
        let mut idx = self.bucket(b).head_idx.load(Relaxed);
        while idx < self.max_elements {
            if self.matches(idx, key) {
                break;
            }
            prev = idx;
            idx = self.slot(idx).next_idx.load(Relaxed);
        }
        (prev, idx)
    }

    unsafe fn unlink_slot(
        &self,
        b: usize,
        prev: u32,
        idx: u32,
        value_out: *mut u8,
        mut copy_bytes: usize,
    ) -> i64 {
        let bh = self.bucket(b);
        let next = self.slot(idx).next_idx.load(Relaxed);
        if !value_out.is_null() {
            let value_size = self.value_size as usize;
            if copy_bytes == 0 || copy_bytes > value_size {
                copy_bytes = value_size;
            }
            atomic_load_bytes(self.value_of(idx), value_out, copy_bytes);
        }
        let link = if prev == END_IDX {
            &bh.head_idx
        } else {
            &self.slot(prev).next_idx
        };
        link.store(next, Release);
        bh.del_gen.fetch_add(1, Release);
        let new_gen = (self.load_state(idx) >> 2).wrapping_add(1);
        self.store_state(idx, (new_gen << 2) | SLOT_FREE);
        self.free_slot(idx);
        self.count.fetch_sub(1, AcqRel);
        0
    }
    #[inline(always)]
    unsafe fn find_slot(&self, key: *const u8, value_out: *mut u8) -> u32 {
        let max = self.max_elements;
        if max == 0 {
            return END_IDX;
        }
        let value_size = self.value_size as usize;
        let bh = self.bucket(self.bucket_index(key));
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
                let eq = self.matches(idx, key);
                if eq && !value_out.is_null() {
                    atomic_load_bytes(self.value_of(idx), value_out, value_size);
                }
                let nxt = self.slot(idx).next_idx.load(Acquire);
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
// Geometry is validated once at creation, then immutable in shared memory.
#[forbid(unsafe_code)]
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
        .checked_add(if lru != 0 {
            n.checked_add(1)?.checked_mul(8)?
        } else {
            0
        })?;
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
pub(crate) fn required_size(n: usize, k: usize, v: usize, lru: u32) -> usize {
    layout(n, k, v, lru).map_or(0, |(_, size)| size)
}
pub(crate) unsafe fn init(base: *mut u8, p: &crate::ffi::MapPlan) {
    let Some((map, total)) = layout(p.entries as usize, p.key as usize, p.width(), p.lru.into())
    else {
        return;
    };
    atomic_zero_bytes(base, total);
    base.cast::<Map>().write(map);
    let map = &*base.cast::<Map>();
    for b in 0..map.num_buckets {
        map.bucket(b as usize).head_idx.store(END_IDX, Relaxed);
    }
}

#[forbid(unsafe_code)]
pub(crate) fn count(map: Option<&Map>) -> u64 {
    map.map_or(0, |m| m.count.load(Acquire) as u64)
}
#[forbid(unsafe_code)]
pub(crate) fn lookup(map: Option<&Map>, find: impl FnOnce(&Map) -> u32) -> *mut u8 {
    let Some(m) = map else {
        return core::ptr::null_mut();
    };
    let i = find(m);
    if i < m.max_elements {
        m.value_of(i)
    } else {
        core::ptr::null_mut()
    }
}
impl Map {
    pub(crate) unsafe fn find(&self, key: *const u8, out: *mut u8, mark: u32) -> u32 {
        if key.is_null() {
            return END_IDX;
        }
        let idx = self.find_slot(key, out);
        if mark != 0 && idx < self.max_elements {
            self.touch(idx)
        }
        idx
    }
}
pub(crate) unsafe fn update(
    base: *mut u8,
    locks: &Stripes,
    blocking: bool,
    key: *const u8,
    value: *const u8,
    flags: u64,
    (offset, size): (usize, usize),
) -> i64 {
    let Some(this) = base.cast::<Map>().as_ref() else {
        return -EINVAL;
    };
    if key.is_null() || value.is_null() {
        return -EINVAL;
    }
    if offset
        .checked_add(size)
        .is_none_or(|end| end > this.value_size as usize)
    {
        return -EINVAL;
    }
    let b = this.bucket_index(key);
    let stripe = &locks[b % locks.len()];
    let mut retries = 3;
    loop {
        // Drop the insertion guard before selecting the LRU victim stripe.
        let rc = stripe.with_lock(true, blocking, || {
            upsert(this, b, key, value, flags, offset, size)
        });
        if rc != -E2BIG || this.lru == 0 {
            return rc;
        }
        if !blocking {
            if retries == 0 {
                return -ENOMEM;
            }
            retries -= 1;
        }
        let rc = evict(this, locks, blocking);
        if rc < 0 && rc != -EAGAIN {
            return rc;
        }
    }
}
unsafe fn upsert(
    this: &Map,
    b: usize,
    key: *const u8,
    value: *const u8,
    flags: u64,
    offset: usize,
    size: usize,
) -> i64 {
    let key_size = this.key_size as usize;
    let value_size = this.value_size as usize;
    let max = this.max_elements;
    let bh = this.bucket(b);
    let head = bh.head_idx.load(Relaxed);
    let (_, idx) = this.find_locked(b, key);
    if idx < max {
        if flags == 1 {
            return -EEXIST;
        }
        let dst = this.value_of(idx).wrapping_add(offset);
        match size {
            8 => atomic_store_bytes(dst, value, 8),
            4 => atomic_store_bytes(dst, value, 4),
            _ => atomic_store_bytes(dst, value, size),
        }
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
    if size < value_size {
        atomic_zero_bytes(vp, value_size);
    }
    atomic_store_bytes(this.key_of(claim), key, key_size);
    atomic_store_bytes(vp.wrapping_add(offset), value, size);
    this.slot(claim).next_idx.store(head, Relaxed);
    if this.lru != 0 {
        atom64(this.lru_meta().wrapping_add(1 + claim as usize)).store(0, Relaxed);
    }
    this.store_state(claim, (gen.wrapping_add(1) << 2) | SLOT_FILLED);
    bh.head_idx.store(claim, Release);
    0
}

pub(crate) unsafe fn erase(
    base: *mut u8,
    locks: &Stripes,
    blocking: bool,
    key: *const u8,
    out: *mut u8,
    bytes: usize,
) -> i64 {
    let Some(this) = base.cast::<Map>().as_ref() else {
        return -EINVAL;
    };
    if key.is_null() {
        return -ENOENT;
    }
    let b = this.bucket_index(key);
    locks[b % locks.len()].with_lock(true, blocking, || {
        let (prev, idx) = this.find_locked(b, key);
        if idx >= this.max_elements {
            return -ENOENT;
        }
        this.unlink_slot(b, prev, idx, out, bytes)
    })
}
unsafe fn evict(this: &Map, locks: &Stripes, blocking: bool) -> i64 {
    let n = this.max_elements as usize;
    let meta = this.lru_meta();
    let start = atom64(meta).fetch_add(1, Relaxed);
    for scanned in 0..2 * n {
        let i = (start as usize).wrapping_add(scanned) % n;
        let state = this.load_state(i as u32);
        if state & 3 != SLOT_FILLED {
            continue;
        }
        let reference = atom64(meta.add(1 + i));
        if scanned < n && reference.swap(0, Relaxed) != 0 {
            continue;
        }
        let b = hash_bytes::<true>(this.key_of(i as u32), this.key_size as usize) as u32
            & (this.num_buckets - 1);
        if scanned > 0 {
            atom64(meta).store(start.wrapping_add(scanned as u64 + 1), Relaxed);
        }
        let b = b as usize;
        return locks[b % locks.len()].with_lock(true, blocking, || {
            if this.load_state(i as u32) != state {
                return -EAGAIN;
            }
            let mut prev = END_IDX;
            let mut idx = this.bucket(b).head_idx.load(Relaxed);
            while idx < this.max_elements {
                if idx == i as u32 {
                    return this.unlink_slot(b, prev, idx, core::ptr::null_mut(), 0);
                }
                prev = idx;
                idx = this.slot(idx).next_idx.load(Relaxed);
            }
            -EAGAIN
        });
    }
    -ENOMEM
}
pub(crate) unsafe fn next_key(base: *mut u8, key: *const u8, next_key: *mut u8) -> i32 {
    let Some(this) = base.cast::<Map>().as_ref() else {
        return -EINVAL as i32;
    };
    if next_key.is_null() {
        return -EINVAL as i32;
    }
    let mut tmp = [0u8; 256];
    let key_size = this.key_size as usize;
    let max = this.max_elements;
    let out = if key_size <= tmp.len() {
        tmp.as_mut_ptr()
    } else {
        next_key
    };
    let found = if key.is_null() {
        END_IDX
    } else {
        this.find_slot(key, core::ptr::null_mut())
    };
    let first = if found < max { found as usize + 1 } else { 0 };
    let mut i = first;
    while i < max as usize {
        let idx = i as u32;
        let mut s1 = this.load_state(idx);
        while s1 & 3 == SLOT_FILLED {
            atomic_load_bytes(this.key_of(idx), out, key_size);
            fence(Acquire);
            let s2 = this.load_state(idx);
            if s1 != s2 {
                s1 = s2;
                continue;
            }
            let same_as_input =
                !key.is_null() && !core::ptr::eq(out, key) && atomic_cmp_bytes(out, key, key_size);
            if same_as_input {
                break;
            }
            if out != next_key {
                atomic_load_bytes(out, next_key, key_size);
            }
            return 0;
        }
        i += 1;
    }
    -ENOENT as i32
}

#[forbid(unsafe_code)]
pub(crate) fn next_prime(mut n: usize) -> usize {
    n = n.max(2);
    loop {
        let mut d = 2;
        while d <= n / d && !n.is_multiple_of(d) {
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
