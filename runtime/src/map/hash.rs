//! Fixed-slot chains. Only full LRU replacement can touch two stripes.
//! Immutable geometry, atomic control words and bounded key/value spans.
#![allow(deprecated)]
use super::{Data, Key};
use crate::sys::{align_up, ShmSlice, View, E2BIG, EAGAIN, EBUSY, EEXIST, EINVAL, ENOENT, ENOMEM};
use core::ptr::null_mut;
use core::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering, Ordering::*};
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
fn record(i: u32, offset: usize) -> u64 {
    ((i as u64 + 1) << 32) | offset as u64
}

record! { Bucket { head_idx:AtomicU32, del_gen:AtomicU32 } }
record! { Slot { state:AtomicU32, next_idx:AtomicU32 } }
impl Slot {
    fn next_tag(state: u32, bucket: usize) -> u32 {
        let generation = state.wrapping_add(GENERATION) & !(TOUCHED | (GENERATION - 1));
        generation | ((bucket % STRIPES) as u32) << 2
    }
    fn load(&self) -> u32 {
        self.state.load(Acquire) & !TOUCHED
    }
    fn store(&self, state: u32) {
        self.state.store(state & !TOUCHED, Release);
    }
    fn publish(&self, bucket: &Bucket, i: u32, tag: u32) {
        let head = &bucket.head_idx;
        self.next_idx.store(head.load(Relaxed), Relaxed);
        self.store(tag | SLOT_FILLED);
        head.store(i, Release);
    }
    fn unlink(&self, bucket: &Bucket, link: &AtomicU32) {
        link.store(self.next_idx.load(Relaxed), Release);
        bucket.del_gen.fetch_add(1, Release);
    }
    fn touch(&self, mark: bool) {
        return_if!(!mark);
        let state = &self.state;
        let old = state.load(Relaxed);
        if old & (TOUCHED | 3) == SLOT_FILLED {
            let _ = state.compare_exchange(old, old | TOUCHED, Relaxed, Relaxed);
        }
    }
}
// The high half of first tags bitmap scans. Each stripe journals one
// link change (slot + 1, bucket) or partial per-CPU write (slot + 1, offset).
record! { Map {
    key_size:u32, value_size:u32, num_buckets:u32, max_elements:u32, lru:u32,
    clock:AtomicU64, slots_offset:usize, val_offset:usize, elem_stride:usize, bank_size:usize,
    first:AtomicU64, pending:[AtomicU64;STRIPES], slice_size:[AtomicU32;STRIPES],
} }
pub(crate) fn next_pow2(n: usize) -> usize {
    n.checked_next_power_of_two().unwrap_or(usize::MAX / 2 + 1)
}
#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
fn hash_words(len: usize, words: impl Iterator<Item = [u8; 8]>) -> u64 {
    words.fold(0x9e37_79b9_7f4a_7c15u64 ^ len as u64, |h, w| {
        mix64(h ^ u64::from_ne_bytes(w))
    })
}
pub fn hash_bytes(key: &[u8]) -> u64 {
    let mut bytes = key.iter().copied();
    hash_words(
        key.len(),
        (0..key.len().div_ceil(8)).map(|_| core::array::from_fn(|_| bytes.next().unwrap_or(0))),
    )
}
impl<'a> View<'a, Map> {
    // Snapshot short keys once. A wide key can change while we hold the
    // stripe, so hash the exact words published and reject a changed bucket.
    fn probe<'b>(
        &'b self,
        key: ShmSlice<'b>,
    ) -> (
        u64,
        impl Fn(u32) -> bool + Clone + 'b,
        impl Fn(ShmSlice) -> bool + 'b,
    ) {
        let len = key.0.len();
        let words = key.snapshot::<8>();
        let hash = hash_words(len, words.clone());
        let expected = words.clone();
        let matches = move |i| self.key_of(i).blocks().eq(expected.clone());
        let store = move |dst: ShmSlice| {
            let written = dst.0.chunks(8).zip(words.clone()).map(|(d, w)| {
                ShmSlice(d).store(&w);
                w
            });
            hash_words(len, written) == hash
        };
        (hash, matches, store)
    }
    #[allow(unsafe_code)]
    fn tables(&self) -> (&[Bucket], &[AtomicU64]) {
        // SAFETY: the aligned bitmap immediately follows the fixed bucket table.
        unsafe {
            let count = self.num_buckets as usize;
            let buckets = some_or_return!(self.slice(size_of::<Map>(), count), (&[], &[]));
            let start = size_of::<Map>() + core::mem::size_of_val(buckets);
            let words = (self.max_elements as usize).div_ceil(64);
            let bitmap = some_or_return!(self.slice(start, words), (&[], &[]));
            (buckets, bitmap)
        }
    }
    #[allow(unsafe_code)]
    fn slot(&self, i: u32) -> Option<&Slot> {
        return_if!(i >= self.max_elements, None);
        unsafe { self.slice(self.slot_offset(i), 1) }?.first()
    }
    fn shared_bucket(&self, i: u32, staged: bool) -> usize {
        let key = if staged {
            self.staged(i)
        } else {
            self.key_of(i)
        };
        self.bucket_index(hash_words(key.0.len(), key.blocks()))
    }
    // Replay only the modified CPU slice, preserving live pointers on other CPUs.
    fn finish_slice(&self, i: u32, state: u32, off: usize, size: usize) {
        let src = self.value_of(i, state ^ BANK).range(0, size);
        self.value_of(i, state).range(off, size).copy(src);
    }
    fn slot_offset(&self, i: u32) -> usize {
        self.slots_offset + i as usize * self.elem_stride
    }
    #[allow(unsafe_code)]
    fn bytes(&self, off: usize, n: usize) -> ShmSlice<'a> {
        // All offsets follow the aligned map header and the validated slot geometry.
        ShmSlice(unsafe { self.slice(off, n) }.unwrap_or_default())
    }
    fn key_of(&self, i: u32) -> ShmSlice<'a> {
        let off = self.slot_offset(i) + size_of::<Slot>();
        self.bytes(off, self.key_size as usize)
    }
    fn value_of(&self, i: u32, state: u32) -> ShmSlice<'a> {
        let bank = if state & BANK == 0 { 0 } else { self.bank_size };
        let off = self.slot_offset(i) + self.val_offset + bank;
        self.bytes(off, self.value_size as usize)
    }
    fn staged(&self, i: u32) -> ShmSlice<'a> {
        let end = self.slot_offset(i) + self.elem_stride;
        self.bytes(end - self.val_offset, self.key_size as usize)
    }
    #[allow(unsafe_code)]
    fn move_tag(&self, i: u32) -> Option<&AtomicU32> {
        unsafe { self.slice(self.slot_offset(i) + self.elem_stride - 8, 1) }?.first()
    }
    fn publish_move(&self, dest: &Bucket, i: u32, slot: &Slot) {
        return_if!(i >= self.max_elements || self.lru == 0);
        let tag = some_or_return!(self.move_tag(i), ()).load(Acquire);
        slot.store(tag | SLOT_WRITING);
        self.key_of(i).copy(self.staged(i));
        slot.publish(dest, i, tag);
    }
    fn bucket_index(&self, hash: u64) -> usize {
        hash as usize & (self.num_buckets as usize - 1)
    }
    fn journal(&self, b: usize) -> &AtomicU64 {
        &self.pending[b % STRIPES]
    }
    // The bitmap is a search hint. Only a free -> owned transition claims a
    // slot, so death before or after clearing the bit is equally recoverable.
    fn alloc_slot(&self, b: usize) -> Option<(u32, u32, &Slot)> {
        let first = self.first.load(Acquire);
        let start = first as u32 as usize;
        for (w, word) in self.tables().1.iter().enumerate().skip(start) {
            let mut bits = word.load(Acquire);
            if bits == 0 {
                let old = (first & TAG_MASK) | w as u64;
                let _ = self.first.compare_exchange(old, old + 1, Relaxed, Relaxed);
            }
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                let i = w as u32 * 64 + bit;
                let slot = self.slot(i)?;
                let old = slot.state.load(Acquire);
                if old & 3 != SLOT_FREE {
                    continue;
                }
                self.journal(b).store(record(i, b), Release);
                let tag = Slot::next_tag(old, b);
                let state = &slot.state;
                let writing = tag | SLOT_WRITING;
                if state
                    .compare_exchange(old, writing, AcqRel, Relaxed)
                    .is_ok()
                {
                    word.fetch_and(!(1 << bit), Relaxed);
                    return Some((i, tag, slot));
                }
                self.journal(b).store(0, Release);
            }
        }
        None
    }
    fn free_slot(&self, i: u32, slot: &Slot) {
        if let Some(word) = self.tables().1.get(i as usize / 64) {
            word.fetch_or(1 << (i % 64), Release);
        }
        let _ = self.first.fetch_update(Release, Relaxed, |old| {
            Some((old & TAG_MASK).wrapping_add(1 << 32) | (old as u32).min(i / 64) as u64)
        });
        slot.store(slot.load() & !(GENERATION - 1));
    }
    // Return the incoming link so erase and CLOCK replacement unlink identically.
    #[inline(always)]
    fn find<'b>(
        &'b self,
        bucket: &'b Bucket,
        order: Ordering,
        matches: impl Fn(u32) -> bool,
    ) -> Option<(&'b AtomicU32, u32, &'b Slot)> {
        let mut link = &bucket.head_idx;
        for _ in 0..self.max_elements {
            let idx = link.load(order);
            let slot = self.slot(idx)?;
            return_if!(matches(idx), Some((link, idx, slot)));
            link = &slot.next_idx;
        }
        None
    }
    fn link(&self, b: usize, i: u32) -> Option<&AtomicU32> {
        self.find(self.tables().0.get(b)?, Acquire, |idx| idx == i)
            .map(|x| x.0)
    }
    // Called under this stripe, including after a second interrupted repair.
    // A lost claim race or an already recycled slot belongs to another stripe.
    fn recover(&self, locks: &Stripes, stripe: usize) -> Result<bool, i64> {
        let stripe = stripe % STRIPES;
        let log = self.journal(stripe);
        let pending = log.load(Acquire);
        return_if!(pending == 0, Ok(false));
        let b = (pending & !MOVE) as u32 as usize;
        let i = ((pending & !SLICE) >> 32) as u32 - 1;
        let slot = self.slot(i).ok_or(-EINVAL)?;
        if pending & SLICE != 0 {
            let size = self.slice_size[stripe].load(Relaxed);
            self.finish_slice(i, slot.load(), pending as u32 as usize, size as usize);
            log.store(0, Release);
            return Ok(false);
        }
        let bucket = self.tables().0.get(b).ok_or(-EINVAL)?;
        if pending & MOVE != 0 {
            let dest = self.shared_bucket(i, true);
            let peer = if stripe == b % STRIPES { dest } else { b } % STRIPES;
            // Recovery never waits for a second stripe. Both logs name the
            // same move until publication. The destination log clears last.
            let _peer = (peer != stripe)
                .then(|| locks.get(peer).and_then(|l| l.take()).ok_or(-EBUSY))
                .transpose()?;
            if self.journal(peer).load(Acquire) == pending {
                if self.link(b, i).is_none() && self.link(dest, i).is_none() {
                    // Death may have interrupted the unlink before invalidating readers.
                    bucket.del_gen.fetch_add(1, Release);
                    self.publish_move(self.tables().0.get(dest).ok_or(-EINVAL)?, i, slot);
                }
                self.journal(b).store(0, Release);
                self.journal(dest).store(0, Release);
            } else {
                log.store(0, Release);
            }
            return Ok(false);
        }
        let state = slot.load();
        let orphan = state & 3 != SLOT_FREE
            && (state >> 2) as usize % STRIPES == stripe
            && self.link(b, i).is_none();
        if orphan {
            bucket.del_gen.fetch_add(1, Release);
            self.free_slot(i, slot);
        }
        log.store(0, Release);
        Ok(orphan)
    }
    fn write(&self, locks: &Stripes, b: usize, f: impl FnOnce(&Bucket) -> i64) -> i64 {
        let lock = some_or_return!(locks.get(b % STRIPES), -EINVAL);
        let bucket = some_or_return!(self.tables().0.get(b), -EINVAL);
        let _guard = status!(lock.acquire_stripe(&bucket.del_gen));
        status!(self.recover(locks, b));
        f(bucket)
    }
    fn visible(&self, i: u32, state: u32) -> bool {
        return_if!(state & 3 != SLOT_FILLED, false);
        let pending = self.journal((state >> 2) as usize).load(Acquire);
        return_if!(pending >> 32 != i as u64 + 1, true);
        let b = (pending & !MOVE) as u32 as usize;
        self.link(b, i).is_some()
            || pending & MOVE != 0 && self.link(self.shared_bucket(i, true), i).is_some()
    }
    #[inline(always)]
    fn find_slot(
        &self,
        hash: u64,
        matches: impl Fn(u32) -> bool,
        copy: impl Fn(ShmSlice),
    ) -> Option<(u32, &Slot, ShmSlice<'a>)> {
        let bh = self.tables().0.get(self.bucket_index(hash))?;
        'retry: loop {
            let generation = bh.del_gen.load(Acquire);
            let mut idx = bh.head_idx.load(Acquire);
            for _ in 0..self.max_elements {
                let Some(slot) = self.slot(idx) else { break };
                let state = slot.load();
                if state & 3 != SLOT_FILLED {
                    continue 'retry;
                }
                let found = if matches(idx) {
                    let value = self.value_of(idx, state);
                    copy(value);
                    Some((idx, slot, value))
                } else {
                    idx = slot.next_idx.load(Acquire);
                    None
                };
                fence(Acquire);
                if state != slot.load() {
                    continue 'retry;
                }
                return_if!(found.is_some(), found);
            }
            fence(Acquire);
            return_if!(generation == bh.del_gen.load(Relaxed), None);
        }
    }
}
// Geometry is validated once at creation, then immutable in shared memory.
pub(crate) fn required_size(n: usize, k: usize, v: usize, lru: bool) -> usize {
    layout(n, k, v, lru, None).unwrap_or(0)
}
fn layout(n: usize, k: usize, v: usize, lru: bool, init: Option<&mut Map>) -> Option<usize> {
    let limit = u32::MAX as usize;
    return_if!(n > limit / 2 || k.max(v) > limit, None);
    let buckets = next_pow2(n);
    let key = 8 + align_up(k, 8)?;
    let bank = align_up(v, 8)?;
    let single = !lru && matches!(v, 1 | 2 | 4 | 8);
    let stride = key * (1 + lru as usize) + bank * (2 - single as usize);
    let slots = size_of::<Map>() + (buckets + n.div_ceil(64)) * 8;
    let total = slots.checked_add(n.checked_mul(stride)?)?;
    if let Some(m) = init {
        (m.key_size, m.value_size, m.lru) = (k as u32, v as u32, lru as u32);
        (m.num_buckets, m.max_elements) = (buckets as u32, n as u32);
        (m.slots_offset, m.val_offset, m.elem_stride, m.bank_size) = (slots, key, stride, bank);
    }
    Some(total)
}
#[allow(unsafe_code)]
pub(crate) unsafe fn init(base: Data, p: &crate::MapPlan) {
    // The allocator zeroed all counters and journals in the private reservation.
    let n = p.entries as usize;
    let m = unsafe { &mut *base.cast::<Map>() };
    layout(n, p.key as usize, p.width(), p.lru, Some(m));
    let view = some_or_return!(unsafe { View::<Map>::new(base) }, ());
    let (buckets, words) = view.tables();
    for b in buckets {
        b.head_idx.store(END_IDX, Relaxed)
    }
    for (i, w) in words.iter().enumerate() {
        w.store(u64::MAX >> (64 - (n - i * 64).min(64)), Relaxed);
    }
}
#[cfg(test)]
#[allow(unsafe_code)]
pub(crate) unsafe fn count(base: Data) -> u64 {
    let m = some_or_return!(unsafe { View::<Map>::new(base) }, 0);
    (0..m.max_elements)
        .filter(|&i| m.slot(i).is_some_and(|slot| m.visible(i, slot.load())))
        .count() as u64
}
#[allow(unsafe_code)]
pub(crate) unsafe fn lookup(base: Data, key: Key, out: Data, mark: bool) -> Data {
    let m = some_or_return!(unsafe { View::<Map>::new(base) }, null_mut());
    return_if!(key.is_null(), null_mut());
    let key = unsafe { ShmSlice::new(key, m.key_size as usize) };
    let (hash, matches, _) = m.probe(key);
    let found = m.find_slot(hash, matches, |src| {
        if !out.is_null() {
            unsafe { super::copy_bytes(out, src.ptr(), src.0.len()) }
        }
    });
    let (_, slot, value) = some_or_return!(found, null_mut());
    slot.touch(mark && m.lru != 0);
    value.ptr()
}
#[allow(unsafe_code)]
pub(crate) unsafe fn update(
    base: Data,
    locks: &Stripes,
    sys: bool,
    key: Key,
    value: *const u8,
    flags: u64,
    (offset, size): (usize, usize),
) -> i64 {
    let this = some_or_return!(unsafe { View::<Map>::new(base) }, -EINVAL);
    return_if!(key.is_null() || value.is_null(), -EINVAL);
    let value_size = this.value_size as usize;
    return_if!(size > value_size || offset > value_size - size, -EINVAL);
    let key = unsafe { ShmSlice::new(key, this.key_size as usize) };
    let value = unsafe { ShmSlice::new(value, size) };
    let (hash, matches, store_key) = this.probe(key);
    let b = this.bucket_index(hash);
    let log = this.journal(b);
    let fill = |dst: ShmSlice| {
        if size < value_size {
            dst.clear();
        }
        dst.range(offset, size).copy(value);
    };
    let upsert = |bucket: &Bucket| {
        if let Some((_, idx, slot)) = this.find(bucket, Relaxed, &matches) {
            return_if!(flags == 1, -EEXIST);
            let state = slot.load();
            let dst = this.value_of(idx, state);
            if matches!(size, 1 | 2 | 4 | 8) || size < value_size && size <= 8 {
                dst.range(offset, size).copy(value);
            } else {
                let next = state.wrapping_add(GENERATION) ^ BANK;
                this.value_of(idx, next).range(0, size).copy(value);
                if size == value_size {
                    slot.store(next);
                } else {
                    // Recovery metadata must never alias a previously returned value.
                    this.slice_size[b % STRIPES].store(size as u32, Relaxed);
                    log.store(SLICE | record(idx, offset), Release);
                    this.finish_slice(idx, state, offset, size);
                    log.store(0, Release);
                }
            }
            slot.touch(this.lru != 0);
            return 0;
        }
        return_if!(flags == 2, -ENOENT);
        let (claim, tag, slot) = some_or_return!(this.alloc_slot(b), -E2BIG);
        fill(this.value_of(claim, tag));
        let rc = if store_key(this.key_of(claim)) {
            slot.publish(bucket, claim, tag);
            0
        } else {
            this.free_slot(claim, slot);
            -EBUSY
        };
        log.store(0, Release);
        rc
    };
    let mut retries = 3;
    loop {
        // Drop the insertion guard before selecting the LRU victim stripe.
        let rc = this.write(locks, b, upsert);
        return_if!(rc != -E2BIG, rc);
        // A different stripe can be the first writer to need the orphan.
        // Never wait for an unrelated live owner.
        if locks.iter().enumerate().any(|(i, lock)| {
            this.journal(i).load(Acquire) != 0
                && lock
                    .take()
                    .is_some_and(|_g| this.recover(locks, i) == Ok(true))
        }) {
            continue;
        }
        return_if!(this.lru == 0, rc);
        if !sys {
            return_if!(retries == 0, -ENOMEM);
            retries -= 1;
        }
        let rc = replace(&this, locks, b, &matches, |i, tag| {
            let staged = this.staged(i);
            return_if!(!store_key(staged), false);
            some_or_return!(this.move_tag(i), false).store(tag, Release);
            fill(this.value_of(i, tag));
            true
        });
        return_if!(rc != -EAGAIN, rc);
    }
}
#[allow(unsafe_code)]
pub(crate) unsafe fn erase(base: Data, locks: &Stripes, key: Key, out: Data, bytes: usize) -> i64 {
    let this = some_or_return!(unsafe { View::<Map>::new(base) }, -EINVAL);
    return_if!(key.is_null(), -ENOENT);
    let (hash, matches, _) = this.probe(unsafe { ShmSlice::new(key, this.key_size as usize) });
    let b = this.bucket_index(hash);
    this.write(locks, b, |bucket| {
        let found = this.find(bucket, Relaxed, &matches);
        let (link, idx, slot) = some_or_return!(found, -ENOENT);
        if !out.is_null() {
            let size = this.value_size as usize;
            let len = if bytes == 0 { size } else { bytes.min(size) };
            unsafe { super::copy_bytes(out, this.value_of(idx, slot.load()).ptr(), len) };
        }
        let log = this.journal(b);
        log.store(record(idx, b), Release);
        slot.unlink(bucket, link);
        this.free_slot(idx, slot);
        log.store(0, Release);
        0
    })
}
fn replace(
    this: &View<'_, Map>,
    locks: &Stripes,
    dest: usize,
    matches: impl Fn(u32) -> bool,
    stage: impl FnOnce(u32, u32) -> bool,
) -> i64 {
    let n = this.max_elements as usize;
    let start = this.clock.fetch_add(1, Relaxed);
    for scanned in 0..2 * n {
        let i = ((start as usize).wrapping_add(scanned) % n) as u32;
        let slot = some_or_return!(this.slot(i), -EINVAL);
        let state = slot.load();
        if state & 3 != SLOT_FILLED
            || scanned < n && slot.state.fetch_and(!TOUCHED, Relaxed) & TOUCHED != 0
        {
            continue;
        }
        let b = this.shared_bucket(i, false);
        if scanned > 0 {
            this.clock
                .store(start.wrapping_add(scanned as u64 + 1), Relaxed);
        }
        let (buckets, _) = this.tables();
        let bucket = some_or_return!(buckets.get(b), -EINVAL);
        let dst = some_or_return!(buckets.get(dest), -EINVAL);
        let (a, z) = (b % STRIPES, dest % STRIPES);
        let acquire = |idx: usize| locks.get(idx).and_then(|l| l.acquire().ok());
        let _first = some_or_return!(acquire(a.min(z)), -EBUSY);
        let _second = (a != z).then(|| acquire(a.max(z)));
        return_if!(matches!(_second, Some(None)), -EBUSY);
        return_if!(
            this.journal(b).load(Acquire) != 0
                || this.journal(dest).load(Acquire) != 0
                || slot.load() != state
                || this.find(dst, Relaxed, matches).is_some(),
            -EAGAIN
        );
        let link = some_or_return!(this.link(b, i), -EAGAIN);
        let tag = Slot::next_tag(state, dest) | (!state & BANK);
        return_if!(!stage(i, tag), -EBUSY);
        let move_id = MOVE | record(i, b);
        this.journal(b).store(move_id, Release);
        this.journal(dest).store(move_id, Release);
        slot.unlink(bucket, link);
        this.publish_move(dst, i, slot);
        this.journal(b).store(0, Release);
        this.journal(dest).store(0, Release);
        return 0;
    }
    -ENOMEM
}
#[allow(unsafe_code)]
pub(crate) unsafe fn next_key(base: Data, key: Key, next_key: Data) -> i32 {
    let this = some_or_return!(unsafe { View::<Map>::new(base) }, -EINVAL as i32);
    return_if!(next_key.is_null(), -EINVAL as i32);
    let mut tmp = [0u8; 256];
    let key_size = this.key_size as usize;
    let out = tmp.get_mut(..key_size).map_or(next_key, <[u8]>::as_mut_ptr);
    let current = (!key.is_null()).then(|| this.probe(unsafe { ShmSlice::new(key, key_size) }));
    let first = current
        .as_ref()
        .and_then(|(hash, matches, _)| this.find_slot(*hash, matches, |_| {}))
        .map_or(0, |(i, _, _)| i + 1);
    for idx in first..this.max_elements {
        let slot = some_or_return!(this.slot(idx), -ENOENT as i32);
        let mut state = slot.load();
        while this.visible(idx, state) {
            let same = current.as_ref().is_some_and(|(_, matches, _)| matches(idx));
            if !same {
                unsafe { super::copy_bytes(out, this.key_of(idx).ptr(), key_size) };
            }
            fence(Acquire);
            let after = slot.load();
            if state != after {
                state = after;
                continue;
            }
            if same {
                break;
            }
            if out != next_key {
                unsafe { crate::sys::atomic_store_bytes(next_key, out, key_size) };
            }
            return 0;
        }
    }
    -ENOENT as i32
}
pub fn next_prime(mut n: usize) -> usize {
    n = n.max(2);
    loop {
        let mut d = 2;
        while d <= n / d && !n.is_multiple_of(d) {
            d += 1;
        }
        return_if!(d > n / d, n);
        n = some_or_return!(n.checked_add(1), n);
    }
}
