//! Fixed-slot chains. Only full LRU replacement can touch two stripes.
//! Geometry is immutable; mutable control uses atomics and shared bytes use raw pointers.
#![allow(deprecated)]
use crate::sys::{
    align_up, atomic_cmp_bytes, atomic_load_bytes, atomic_store_bytes, atomic_zero_bytes, load32,
    offset, store32, E2BIG, EAGAIN, EEXIST, EINVAL, ENOENT, ENOMEM,
};
use core::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering::*};
const SLOT_FREE: u32 = 0;
const SLOT_FILLED: u32 = 1;
const SLOT_WRITING: u32 = 2;
const END_IDX: u32 = u32::MAX;
const TAG_MASK: u64 = !0xFFFF_FFFFu64;
pub(crate) const STRIPES: usize = 64;
const SLICE: u64 = 1 << 63;
const MOVE: u64 = 1 << 31;
const BANK: u32 = 1 << 8;
const GENERATION: u32 = BANK << 1;
type Stripes = [crate::shm::lock::ShmLock];
const TOUCHED: u32 = 1 << 31;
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
    clock: AtomicU64,
    slots_offset: usize,
    val_offset: usize,
    elem_stride: usize,
    bank_size: usize,
    // First possibly nonempty bitmap word. A free changes the upper tag
    // so a concurrent scan cannot advance past a newly returned slot.
    first: AtomicU64,
    // One in-flight link change per writer. High word is slot + 1, low is bucket.
    pending: [AtomicU64; STRIPES],
    slice_size: [AtomicU32; STRIPES],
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
    return_if!(key.is_null(), 0);
    hash_bytes::<false>(key, n)
}
#[forbid(unsafe_code)]
impl Map {
    fn slot_raw(&self, i: u32) -> *mut u8 {
        offset(self, self.slots_offset + i as usize * self.elem_stride)
    }
    fn key_of(&self, i: u32) -> *mut u8 {
        self.slot_raw(i).wrapping_add(core::mem::size_of::<Slot>())
    }
    fn value_of(&self, i: u32, state: u32) -> *mut u8 {
        let bank = if state & BANK == 0 { 0 } else { self.bank_size };
        self.slot_raw(i).wrapping_add(self.val_offset + bank)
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
        self.slot(i).state.load(Acquire) & !TOUCHED
    }
    unsafe fn store_state(&self, i: u32, s: u32) {
        self.slot(i).state.store(s & !TOUCHED, Release);
    }
    unsafe fn touch(&self, i: u32) {
        return_if!(self.lru == 0);
        let state = &self.slot(i).state;
        let old = state.load(Relaxed);
        if old & (TOUCHED | 3) == SLOT_FILLED {
            let _ = state.compare_exchange(old, old | TOUCHED, Relaxed, Relaxed);
        }
    }
    unsafe fn bucket_index(&self, key: *const u8) -> usize {
        let key_size = self.key_size as usize;
        let nb = self.num_buckets as usize;
        hash(key_size, |n| read(key, n)) as usize & (nb - 1)
    }
    unsafe fn available(&self, word: usize) -> &AtomicU64 {
        &*offset(self, size_of::<Map>() + self.num_buckets as usize * 8)
            .cast::<AtomicU64>()
            .add(word)
    }
    fn journal(&self, b: usize) -> &AtomicU64 {
        &self.pending[b % STRIPES]
    }
    fn begin(&self, b: usize, i: u32) {
        self.journal(b)
            .store(((i as u64 + 1) << 32) | b as u64, Release);
    }
    // The bitmap is a search hint. Only a free -> owned transition claims a
    // slot, so death before or after clearing the bit is equally recoverable.
    unsafe fn alloc_slot(&self, b: usize) -> Option<(u32, u32)> {
        let words = (self.max_elements as usize).div_ceil(64);
        let first = self.first.load(Acquire);
        for w in (first as u32 as usize)..words {
            let word = self.available(w);
            let mut bits = word.load(Acquire);
            if bits == 0 {
                let expected = (first & TAG_MASK) | w as u64;
                let _ = self
                    .first
                    .compare_exchange(expected, expected + 1, Relaxed, Relaxed);
            }
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                let i = w as u32 * 64 + bit;
                let state = &self.slot(i).state;
                let old = state.load(Acquire);
                if old & 3 != SLOT_FREE {
                    continue;
                }
                self.begin(b, i);
                let tag = (old & !(GENERATION - 1)).wrapping_add(GENERATION) & !TOUCHED
                    | ((b % STRIPES) as u32) << 2;
                if state
                    .compare_exchange(old, tag | SLOT_WRITING, AcqRel, Relaxed)
                    .is_ok()
                {
                    word.fetch_and(!(1 << bit), Relaxed);
                    return Some((i, tag));
                }
                self.journal(b).store(0, Release);
            }
        }
        None
    }
    unsafe fn free_slot(&self, i: u32) {
        self.available(i as usize / 64)
            .fetch_or(1 << (i % 64), Release);
        let _ = self.first.fetch_update(Release, Relaxed, |old| {
            Some((old & TAG_MASK).wrapping_add(1 << 32) | (old as u32).min(i / 64) as u64)
        });
        self.store_state(i, self.load_state(i) & !(GENERATION - 1));
    }
    unsafe fn link(&self, b: usize, i: u32) -> Option<&AtomicU32> {
        let mut link = &self.bucket(b).head_idx;
        for _ in 0..self.max_elements {
            let idx = link.load(Acquire);
            return_if!(idx >= self.max_elements, None);
            return_if!(idx == i, Some(link));
            link = &self.slot(idx).next_idx;
        }
        None
    }
    // Replay only the modified CPU slice. Replacing the whole bank would
    // overwrite unrelated writes through live pointers on other CPUs.
    unsafe fn finish_slice(&self, i: u32, offset: usize, size: usize) {
        let state = self.load_state(i);
        let src = self.value_of(i, state ^ BANK);
        atomic_store_bytes(self.value_of(i, state).add(offset), src, size);
    }
    // Called under this stripe, including after a second interrupted repair.
    // A lost claim race or an already recycled slot belongs to another stripe.
    unsafe fn recover(&self, locks: &Stripes, stripe: usize) -> Result<bool, i64> {
        let log = self.journal(stripe);
        let pending = log.load(Acquire);
        return_if!(pending == 0, Ok(false));
        let b = (pending & !MOVE) as u32 as usize;
        let i = ((pending & !SLICE) >> 32) as u32 - 1;
        if pending & SLICE != 0 {
            let size = self.slice_size[stripe % STRIPES].load(Relaxed);
            self.finish_slice(i, pending as u32 as usize, size as usize);
            log.store(0, Release);
            return Ok(false);
        }
        if pending & MOVE != 0 {
            let dest = self.staged_bucket(i);
            let peer = if stripe % STRIPES == b % STRIPES {
                dest % STRIPES
            } else {
                b % STRIPES
            };
            // Recovery never waits for a second stripe. Both logs name the
            // same move until publication. The destination log clears last.
            let _peer = (peer != stripe % STRIPES)
                .then(|| {
                    locks
                        .get(peer)
                        .and_then(|l| l.take(false))
                        .ok_or(-crate::sys::EBUSY)
                })
                .transpose()?;
            if self.journal(peer).load(Acquire) == pending {
                if self.link(b, i).is_none() && self.link(dest, i).is_none() {
                    // Death may have interrupted the unlink before invalidating readers.
                    self.bucket(b).del_gen.fetch_add(1, Release);
                    self.publish_move(dest, i);
                }
                self.journal(b).store(0, Release);
                self.journal(dest).store(0, Release);
            } else {
                log.store(0, Release);
            }
            return Ok(false);
        }
        let state = self.load_state(i);
        let orphan = state & 3 != SLOT_FREE
            && (state >> 2) as usize % STRIPES == stripe % STRIPES
            && self.link(b, i).is_none();
        if orphan {
            self.bucket(b).del_gen.fetch_add(1, Release);
            self.free_slot(i);
        }
        log.store(0, Release);
        Ok(orphan)
    }
    unsafe fn write(
        &self,
        locks: &Stripes,
        b: usize,
        blocking: bool,
        f: impl FnOnce() -> i64,
    ) -> i64 {
        let lock = some_or_return!(locks.get(b % STRIPES), -EINVAL);
        let _guard = match lock.acquire_stripe(blocking, &self.bucket(b).del_gen) {
            Ok(g) => g,
            Err(e) => return e.into(),
        };
        match self.recover(locks, b) {
            Ok(_) => f(),
            Err(e) => e,
        }
    }
    unsafe fn visible(&self, i: u32, state: u32) -> bool {
        return_if!(state & 3 != SLOT_FILLED, false);
        let pending = self.journal((state >> 2) as usize).load(Acquire);
        if pending >> 32 != i as u64 + 1 {
            return true;
        }
        let b = (pending & !MOVE) as u32 as usize;
        self.link(b, i).is_some()
            || (pending & MOVE != 0 && self.link(self.staged_bucket(i), i).is_some())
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
            atomic_load_bytes(
                self.value_of(idx, self.load_state(idx)),
                value_out,
                copy_bytes,
            );
        }
        let link = if prev == END_IDX {
            &bh.head_idx
        } else {
            &self.slot(prev).next_idx
        };
        self.begin(b, idx);
        link.store(next, Release);
        bh.del_gen.fetch_add(1, Release);
        self.free_slot(idx);
        self.journal(b).store(0, Release);
        0
    }
    #[inline(always)]
    unsafe fn find_slot(&self, key: *const u8, value_out: *mut u8) -> u32 {
        let max = self.max_elements;
        return_if!(max == 0, END_IDX);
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
                    atomic_load_bytes(self.value_of(idx, s1), value_out, value_size);
                }
                let nxt = self.slot(idx).next_idx.load(Acquire);
                fence(Acquire);
                if s1 != self.load_state(idx) {
                    restart = true;
                    break;
                }
                return_if!(eq, idx);
                idx = nxt;
            }
            fence(Acquire);
            return_if!(!restart && d1 == bh.del_gen.load(Relaxed), END_IDX);
        }
    }
}
// Geometry is validated once at creation, then immutable in shared memory.
#[forbid(unsafe_code)]
fn layout(n: usize, k: usize, v: usize, lru: u32) -> Option<(Map, usize)> {
    return_if!(
        n > u32::MAX as usize / 2 || k > u32::MAX as usize || v > u32::MAX as usize,
        None
    );
    let buckets = next_pow2(n);
    let val_offset = 8usize.checked_add(align_up(k, 8)?)?;
    let banks = if lru == 0 && matches!(v, 1 | 2 | 4 | 8) {
        1
    } else {
        2
    };
    let bank_size = align_up(v, 8)?;
    let elem_stride = val_offset
        .checked_add(bank_size.checked_mul(banks)?)?
        .checked_add(if lru == 0 { 0 } else { val_offset })?;
    let slots_offset =
        core::mem::size_of::<Map>().checked_add((buckets + n.div_ceil(64)).checked_mul(8)?)?;
    let total = slots_offset.checked_add(n.checked_mul(elem_stride)?)?;
    Some((
        Map {
            key_size: k as u32,
            value_size: v as u32,
            num_buckets: buckets as u32,
            max_elements: n as u32,
            lru,
            clock: AtomicU64::new(0),
            slots_offset,
            val_offset,
            elem_stride,
            bank_size,
            first: AtomicU64::new(0),
            pending: [const { AtomicU64::new(0) }; STRIPES],
            slice_size: [const { AtomicU32::new(0) }; STRIPES],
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
    for w in 0..(map.max_elements as usize).div_ceil(64) {
        let n = (map.max_elements as usize - w * 64).min(64);
        map.available(w).store(u64::MAX >> (64 - n), Relaxed);
    }
}
pub(crate) unsafe fn count(map: Option<&Map>) -> u64 {
    map.map_or(0, |m| {
        (0..m.max_elements)
            .filter(|&i| m.visible(i, m.load_state(i)))
            .count() as u64
    })
}
pub(crate) unsafe fn lookup(map: Option<&Map>, find: impl FnOnce(&Map) -> u32) -> *mut u8 {
    let m = some_or_return!(map, core::ptr::null_mut());
    let i = find(m);
    if i < m.max_elements {
        m.value_of(i, m.load_state(i))
    } else {
        core::ptr::null_mut()
    }
}
impl Map {
    pub(crate) unsafe fn find(&self, key: *const u8, out: *mut u8, mark: u32) -> u32 {
        return_if!(key.is_null(), END_IDX);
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
    let this = some_or_return!(base.cast::<Map>().as_ref(), -EINVAL);
    return_if!(key.is_null() || value.is_null(), -EINVAL);
    return_if!(
        offset
            .checked_add(size)
            .is_none_or(|end| end > this.value_size as usize),
        -EINVAL
    );
    let b = this.bucket_index(key);
    let mut retries = 3;
    loop {
        // Drop the insertion guard before selecting the LRU victim stripe.
        let rc = this.write(locks, b, blocking, || {
            upsert(this, b, key, value, flags, offset, size)
        });
        return_if!(rc != -E2BIG, rc);
        // A different stripe can be the first writer to need the orphan.
        // Never wait for an unrelated live owner.
        if locks.iter().enumerate().any(|(i, lock)| {
            this.journal(i).load(Acquire) != 0
                && lock
                    .take(false)
                    .is_some_and(|_g| this.recover(locks, i) == Ok(true))
        }) {
            continue;
        }
        return_if!(this.lru == 0, rc);
        if !blocking {
            return_if!(retries == 0, -ENOMEM);
            retries -= 1;
        }
        let rc = replace(this, locks, blocking, b, key, value, (offset, size));
        return_if!(rc != -EAGAIN, rc);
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
        return_if!(flags == 1, -EEXIST);
        let state = this.load_state(idx);
        let dst = this.value_of(idx, state);
        if matches!(size, 1 | 2 | 4 | 8) {
            atomic_store_bytes(dst.add(offset), value, size);
        } else if size < value_size && size <= 8 {
            let mut word = [0u8; 8];
            core::ptr::copy_nonoverlapping(value, word.as_mut_ptr(), size);
            atomic_store_bytes(dst.add(offset), word.as_ptr(), 8);
        } else {
            let next = state.wrapping_add(GENERATION) ^ BANK;
            let target = this.value_of(idx, next);
            atomic_store_bytes(target, value, size);
            if size == value_size {
                this.store_state(idx, next);
            } else {
                // Recovery metadata must never alias a previously returned value.
                this.slice_size[b % STRIPES].store(size as u32, Relaxed);
                this.journal(b)
                    .store(SLICE | ((idx as u64 + 1) << 32) | offset as u64, Release);
                this.finish_slice(idx, offset, size);
                this.journal(b).store(0, Release);
            }
        }
        this.touch(idx);
        return 0;
    }
    return_if!(flags == 2, -ENOENT);
    let (claim, tag) = some_or_return!(this.alloc_slot(b), -E2BIG);
    let vp = this.value_of(claim, tag);
    if size < value_size {
        atomic_zero_bytes(vp, value_size);
    }
    atomic_store_bytes(this.key_of(claim), key, key_size);
    atomic_store_bytes(vp.wrapping_add(offset), value, size);
    this.slot(claim).next_idx.store(head, Relaxed);
    this.store_state(claim, tag | SLOT_FILLED);
    bh.head_idx.store(claim, Release);
    this.journal(b).store(0, Release);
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
    let this = some_or_return!(base.cast::<Map>().as_ref(), -EINVAL);
    return_if!(key.is_null(), -ENOENT);
    let b = this.bucket_index(key);
    this.write(locks, b, blocking, || {
        let (prev, idx) = this.find_locked(b, key);
        return_if!(idx >= this.max_elements, -ENOENT);
        this.unlink_slot(b, prev, idx, out, bytes)
    })
}
impl Map {
    // One spare key and the inactive value bank hold a complete replacement.
    fn staged(&self, i: u32) -> *mut u8 {
        self.slot_raw(i)
            .wrapping_add(self.elem_stride - self.val_offset)
    }
    unsafe fn staged_bucket(&self, i: u32) -> usize {
        hash_bytes::<true>(self.staged(i), self.key_size as usize) as usize
            & (self.num_buckets as usize - 1)
    }
    unsafe fn publish_move(&self, dest: usize, i: u32) {
        let staged = self.staged(i);
        let tag = load32(staged.add(self.val_offset - 8).cast());
        let head = &self.bucket(dest).head_idx;
        self.store_state(i, tag | SLOT_WRITING);
        atomic_store_bytes(self.key_of(i), staged, self.key_size as usize);
        self.slot(i).next_idx.store(head.load(Relaxed), Relaxed);
        self.store_state(i, tag | SLOT_FILLED);
        head.store(i, Release);
    }
}
unsafe fn replace(
    this: &Map,
    locks: &Stripes,
    blocking: bool,
    dest: usize,
    key: *const u8,
    value: *const u8,
    (offset, size): (usize, usize),
) -> i64 {
    let n = this.max_elements as usize;
    let start = this.clock.fetch_add(1, Relaxed);
    for scanned in 0..2 * n {
        let i = (start as usize).wrapping_add(scanned) % n;
        let state = this.load_state(i as u32);
        if state & 3 != SLOT_FILLED {
            continue;
        }
        let reference = &this.slot(i as u32).state;
        if scanned < n && reference.fetch_and(!TOUCHED, Relaxed) & TOUCHED != 0 {
            continue;
        }
        let b = hash_bytes::<true>(this.key_of(i as u32), this.key_size as usize) as u32
            & (this.num_buckets - 1);
        if scanned > 0 {
            this.clock
                .store(start.wrapping_add(scanned as u64 + 1), Relaxed);
        }
        let b = b as usize;
        let (a, z) = (b % STRIPES, dest % STRIPES);
        let acquire = |idx: usize| locks.get(idx).and_then(|l| l.acquire(blocking).ok());
        let _first = some_or_return!(acquire(a.min(z)), -crate::sys::EBUSY);
        let _second = if a != z {
            Some(some_or_return!(acquire(a.max(z)), -crate::sys::EBUSY))
        } else {
            None
        };
        let i = i as u32;
        return_if!(
            this.journal(b).load(Acquire) != 0
                || this.journal(dest).load(Acquire) != 0
                || this.load_state(i) != state
                || this.find_locked(dest, key).1 != END_IDX,
            -EAGAIN
        );
        let link = some_or_return!(this.link(b, i), -EAGAIN);
        let tag = (state.wrapping_add(GENERATION) & !(GENERATION - 1)) ^ ((state ^ BANK) & BANK)
            | ((z as u32) << 2);
        let staged = this.staged(i);
        let target = this.value_of(i, tag);
        atomic_store_bytes(staged, key, this.key_size as usize);
        store32(staged.add(this.val_offset - 8).cast(), tag);
        if size < this.value_size as usize {
            atomic_zero_bytes(target, this.value_size as usize);
        }
        atomic_store_bytes(target.add(offset), value, size);
        let move_id = ((i as u64 + 1) << 32) | MOVE | b as u64;
        this.journal(b).store(move_id, Release);
        this.journal(dest).store(move_id, Release);
        link.store(this.slot(i).next_idx.load(Relaxed), Release);
        this.bucket(b).del_gen.fetch_add(1, Release);
        this.publish_move(dest, i);
        this.journal(b).store(0, Release);
        this.journal(dest).store(0, Release);
        return 0;
    }
    -ENOMEM
}
pub(crate) unsafe fn next_key(base: *mut u8, key: *const u8, next_key: *mut u8) -> i32 {
    let this = some_or_return!(base.cast::<Map>().as_ref(), -EINVAL as i32);
    return_if!(next_key.is_null(), -EINVAL as i32);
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
        while this.visible(idx, s1) {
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
        return_if!(d > n / d, n);
        let next = some_or_return!(n.checked_add(1), n);
        n = next;
    }
}
