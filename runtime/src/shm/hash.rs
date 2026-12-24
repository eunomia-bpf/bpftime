//! Fixed-slot chains. Only full LRU replacement can touch two stripes.
//! Immutable geometry, atomic control words and bounded key/value spans.

use crate::map::{Data, Key};
use crate::sys::{ShmSlice, View, E2BIG, EAGAIN, EBUSY, EEXIST, EINVAL, ENOENT, ENOMEM};
use crate::Slab;
use core::ptr::null_mut;
use core::sync::atomic::{Ordering::*, *};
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
type Link<'a> = (&'a AtomicU32, u32, &'a Slot);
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
    // Keep the first word for the whole probe. Short keys need no second
    // read or tail comparison, even when a lookup retries after slot reuse.
    #[inline(always)]
    #[allow(unsafe_code)]
    fn probe<'b>(&'b self, key: ShmSlice<'b>) -> (u64, [u8; 8], impl Fn(u32) -> bool + Copy + 'b) {
        let len = key.0.len();
        let (hash, word) = if (1..=8).contains(&len) {
            let word = key.word();
            (hash_words(len, core::iter::once(word)), word)
        } else {
            (hash_words(len, key.blocks()), [0; 8])
        };
        let expected32 = u32::from_ne_bytes(word.as_chunks::<4>().0[0]);
        let expected64 = u64::from_ne_bytes(word);
        let matches = move |i| {
            // Probes always use key_size. slots_valid covers aligned 4/8-byte loads.
            let off = self.slot_offset(i) + size_of::<Slot>();
            if len == 4 {
                let p = self.offset(off).cast::<u32>();
                return unsafe { AtomicU32::from_ptr(p).load(Relaxed) } == expected32;
            }
            if len == 8 {
                let p = self.offset(off).cast::<u64>();
                return unsafe { AtomicU64::from_ptr(p).load(Relaxed) } == expected64;
            }
            let other = self.key_of(i);
            return_if!(len <= 8, other.word() == word);
            other.blocks::<8>().eq(key.blocks())
        };
        (hash, word, matches)
    }
    #[inline(always)]
    fn slots_valid(&self) -> bool {
        let end = (self.max_elements as usize)
            .checked_mul(self.elem_stride)
            .and_then(|span| self.slots_offset.checked_add(span));
        self.slots_offset >= size_of::<Map>()
            && (self.slots_offset | self.elem_stride) & 7 == 0
            && size_of::<Slot>() + self.key_size as usize <= self.elem_stride
            && end.is_some_and(|n| n <= self.len())
    }
    #[inline(always)]
    #[allow(unsafe_code)]
    fn buckets(&self) -> &[Bucket] {
        unsafe { self.slice(size_of::<Map>(), self.num_buckets as usize) }.unwrap_or_default()
    }
    #[inline(always)]
    #[allow(unsafe_code)]
    fn bitmap(&self) -> &[AtomicU64] {
        // SAFETY: the aligned bitmap immediately follows the fixed bucket table.
        let start = size_of::<Map>() + self.num_buckets as usize * size_of::<Bucket>();
        let words = (self.max_elements as usize).div_ceil(64);
        unsafe { self.slice(start, words) }.unwrap_or_default()
    }
    #[allow(unsafe_code)]
    #[inline(always)]
    fn slot(&self, i: u32) -> Option<&Slot> {
        return_if!(i >= self.max_elements, None);
        // All callers validate the aligned slot extent before walking the chain.
        Some(unsafe { &*self.offset(self.slot_offset(i)).cast::<Slot>() })
    }
    fn shared_bucket(&self, key: ShmSlice) -> usize {
        self.bucket_index(hash_words(key.0.len(), key.blocks()))
    }
    // Replay only the modified CPU slice, preserving live pointers on other CPUs.
    fn finish_slice(&self, i: u32, state: u32, off: usize, size: usize) {
        let src = self.value_of(i, state ^ BANK).range(0, size);
        self.value_of(i, state).range(off, size).copy(src);
    }
    #[inline(always)]
    fn slot_offset(&self, i: u32) -> usize {
        self.slots_offset + i as usize * self.elem_stride
    }
    #[allow(unsafe_code)]
    #[inline(always)]
    fn bytes(&self, off: usize, n: usize) -> ShmSlice<'a> {
        // All offsets follow the aligned map header and the validated slot geometry.
        ShmSlice(unsafe { self.slice(off, n) }.unwrap_or_default())
    }
    #[inline(always)]
    fn key_of(&self, i: u32) -> ShmSlice<'a> {
        let off = self.slot_offset(i) + size_of::<Slot>();
        self.bytes(off, self.key_size as usize)
    }
    #[inline(always)]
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
        let Some(tag) = self.move_tag(i) else { return };
        let tag = tag.load(Acquire);
        slot.store(tag | SLOT_WRITING);
        self.key_of(i).copy(self.staged(i));
        slot.publish(dest, i, tag);
    }
    #[inline(always)]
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
        for (w, word) in self.bitmap().iter().enumerate().skip(start) {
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
                let state = &slot.state;
                let old = state.load(Acquire);
                if old & 3 != SLOT_FREE {
                    continue;
                }
                self.journal(b).store(record(i, b), Release);
                let tag = Slot::next_tag(old, b);
                let claim = state.compare_exchange(old, tag | SLOT_WRITING, AcqRel, Relaxed);
                if claim.is_ok() {
                    word.fetch_and(!(1 << bit), Relaxed);
                    return Some((i, tag, slot));
                }
                self.journal(b).store(0, Release);
            }
        }
        None
    }
    fn free_slot(&self, i: u32, slot: &Slot) {
        if let Some(word) = self.bitmap().get(i as usize / 64) {
            word.fetch_or(1 << (i % 64), Release);
        }
        self.first.update(Release, Relaxed, |old| {
            (old & TAG_MASK).wrapping_add(1 << 32) | (old as u32).min(i / 64) as u64
        });
        slot.store(slot.load() & !(GENERATION - 1));
    }
    // Return the incoming link so erase and CLOCK replacement unlink identically.
    #[inline(always)]
    fn find<'b>(&'b self, bucket: &'b Bucket, matches: impl Fn(u32) -> bool) -> Option<Link<'b>> {
        let mut link = &bucket.head_idx;
        for _ in 0..self.max_elements {
            let idx = link.load(Acquire);
            let slot = self.slot(idx)?;
            return_if!(matches(idx), Some((link, idx, slot)));
            link = &slot.next_idx;
        }
        None
    }
    fn link(&self, b: usize, i: u32) -> Option<&AtomicU32> {
        self.find(self.buckets().get(b)?, |idx| idx == i)
            .map(|x| x.0)
    }
    // Called under this stripe, including after a second interrupted repair.
    // A lost claim race or an already recycled slot belongs to another stripe.
    #[cold]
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
        let bucket = self.buckets().get(b).ok_or(-EINVAL)?;
        if pending & MOVE != 0 {
            let dest = self.shared_bucket(self.staged(i));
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
                    self.publish_move(self.buckets().get(dest).ok_or(-EINVAL)?, i, slot);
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
    fn visible(&self, i: u32, state: u32) -> bool {
        return_if!(state & 3 != SLOT_FILLED, false);
        let pending = self.journal((state >> 2) as usize).load(Acquire);
        return_if!(pending >> 32 != i as u64 + 1, true);
        let b = (pending & !MOVE) as u32 as usize;
        self.link(b, i).is_some()
            || pending & MOVE != 0 && self.link(self.shared_bucket(self.staged(i)), i).is_some()
    }
    #[inline(always)]
    fn find_slot(
        &self,
        hash: u64,
        matches: impl Fn(u32) -> bool,
        copy: impl Fn(ShmSlice),
    ) -> Option<(u32, &Slot, ShmSlice<'a>)> {
        let bh = self.buckets().get(self.bucket_index(hash))?;
        return_if!(!self.slots_valid(), None);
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
// The reservation must return private, zeroed and aligned storage of the requested size.
#[allow(unsafe_code)]
pub(crate) unsafe fn create(
    p: &crate::MapPlan,
    reserve: impl FnOnce(usize) -> Result<Data, i32>,
) -> Result<(), i32> {
    let (n, k, v, lru) = (p.entries as usize, p.key as usize, p.width(), p.lru);
    let limit = u32::MAX as usize;
    let overflow = -E2BIG as i32;
    return_if!(n > limit / 2 || k.max(v) > limit, Err(overflow));
    let buckets = next_pow2(n);
    // Key and value sizes are bounded by u32::MAX above.
    let key = 8 + k.next_multiple_of(8);
    let bank = v.next_multiple_of(8);
    let single = !lru && matches!(v, 1 | 2 | 4 | 8);
    let stride = key * (1 + lru as usize) + bank * (2 - single as usize);
    let slots = size_of::<Map>() + (buckets + n.div_ceil(64)) * 8;
    let bytes = n.checked_mul(stride).ok_or(overflow)?;
    let total = slots.checked_add(bytes).ok_or(overflow)?;
    let base = reserve(total)?;
    // The allocator zeroed all counters and journals in the private reservation.
    let m = unsafe { &mut *base.cast::<Map>() };
    (m.key_size, m.value_size, m.lru) = (k as u32, v as u32, lru as u32);
    (m.num_buckets, m.max_elements) = (buckets as u32, n as u32);
    (m.slots_offset, m.val_offset, m.elem_stride, m.bank_size) = (slots, key, stride, bank);
    let view = unsafe { View::<Map>::from_region(base, total, 0) }.ok_or(-EINVAL as i32)?;
    for b in view.buckets() {
        b.head_idx.store(END_IDX, Relaxed)
    }
    for (i, w) in view.bitmap().iter().enumerate() {
        w.store(u64::MAX >> (64 - (n - i * 64).min(64)), Relaxed);
    }
    Ok(())
}
#[cfg(test)]
#[allow(unsafe_code)]
pub(crate) unsafe fn count(base: Data) -> u64 {
    let m = some_or_return!(unsafe { View::<Map>::new(base) }, 0);
    return_if!(!m.slots_valid(), 0);
    (0..m.max_elements)
        .filter(|&i| m.slot(i).is_some_and(|slot| m.visible(i, slot.load())))
        .count() as u64
}
#[allow(unsafe_code)]
#[inline(always)]
pub(crate) unsafe fn lookup_in(slab: &View<'_, Slab>, key: Key, out: Data, mark: bool) -> Data {
    unsafe { probe(slab.payload::<Map>(), key, out, mark) }
}
#[cfg(test)]
#[allow(unsafe_code)]
pub(crate) unsafe fn lookup(base: Data, key: Key, out: Data, mark: bool) -> Data {
    unsafe { probe(View::<Map>::new(base), key, out, mark) }
}
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn probe(view: Option<View<'_, Map>>, key: Key, out: Data, mark: bool) -> Data {
    let m = some_or_return!(view, null_mut());
    return_if!(key.is_null(), null_mut());
    // Either end can be a live map value. ShmSlice copies one atomic word at a time.
    let find = |len| {
        let (hash, _, matches) = m.probe(unsafe { ShmSlice::new(key, len) });
        m.find_slot(hash, matches, |src| {
            if !out.is_null() {
                unsafe { ShmSlice::new(out, src.0.len()) }.copy(src)
            }
        })
    };
    let found = match m.key_size {
        4 => find(4),
        8 => find(8),
        n => find(n as usize),
    };
    let (_, slot, value) = some_or_return!(found, null_mut());
    slot.touch(mark && m.lru != 0);
    value.ptr()
}
#[allow(unsafe_code)]
pub(crate) unsafe fn mutate(
    m: &View<'_, Slab>,
    key: Key,
    value: Data,
    op: Option<u64>,
    sys: bool,
) -> i64 {
    let this = some_or_return!(unsafe { m.payload::<Map>() }, -EINVAL);
    return_if!(!this.slots_valid(), -EINVAL);
    let locks = m.locks();
    let p = &m.plan;
    let erase = op.is_none();
    let mut flags = op.unwrap_or(0);
    if p.slots != 0 {
        flags &= u32::MAX as u64;
    }
    return_if!(flags > 2 || !erase && value.is_null(), -EINVAL);
    return_if!(key.is_null(), if erase { -ENOENT } else { -EINVAL });
    let (offset, size) = status!(p.hash_range(sys || erase));
    let value_size = this.value_size as usize;
    return_if!(offset + size > value_size, -EINVAL);
    let key = unsafe { ShmSlice::new(key, this.key_size as usize) };
    let (hash, word, matches) = this.probe(key);
    let b = this.bucket_index(hash);
    // A caller may change a wide key after we select the stripe. Check the
    // exact words published before linking the slot into the bucket.
    let store_key = |dst: ShmSlice| {
        if key.0.len() <= 8 {
            dst.store(&word);
            return true;
        }
        dst.copy(key);
        hash_words(dst.0.len(), dst.blocks()) == hash
    };
    let log = this.journal(b);
    let lock = some_or_return!(locks.get(b % STRIPES), -EINVAL);
    let bucket = some_or_return!(this.buckets().get(b), -EINVAL);
    let mut retries = 3u8;
    loop {
        let guard = status!(lock.acquire_stripe(&bucket.del_gen));
        if log.load(Acquire) != 0 {
            status!(this.recover(locks, b));
        }
        let hit = this.find(bucket, matches);
        if erase {
            let (link, idx, slot) = some_or_return!(hit, -ENOENT);
            if !value.is_null() {
                unsafe { ShmSlice::new(value, size) }.copy(this.value_of(idx, slot.load()));
            }
            log.store(record(idx, b), Release);
            slot.unlink(bucket, link);
            this.free_slot(idx, slot);
            log.store(0, Release);
            return 0;
        }
        let value = unsafe { ShmSlice::new(value, size) };
        let fill = |dst: ShmSlice| {
            if size < value_size {
                dst.clear();
            }
            dst.range(offset, size).copy(value);
        };
        if let Some((_, idx, slot)) = hit {
            return_if!(flags == 1, -EEXIST);
            let state = slot.load();
            if matches!(size, 1 | 2 | 4 | 8) || size < value_size && size < 8 {
                // Publish an odd-sized CPU slice as one zero-padded stride.
                let width = if size.is_power_of_two() { size } else { 8 };
                let dst = this.value_of(idx, state).range(offset, width);
                dst.store(&value.word());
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
        if let Some((claim, tag, slot)) = this.alloc_slot(b) {
            fill(this.value_of(claim, tag));
            let rc = if store_key(this.key_of(claim)) {
                slot.publish(bucket, claim, tag);
                0
            } else {
                this.free_slot(claim, slot);
                -EBUSY
            };
            log.store(0, Release);
            return rc;
        }
        // Drop the insertion guard before selecting the LRU victim stripe.
        drop(guard);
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
        return_if!(this.lru == 0, -E2BIG);
        return_if!(!sys && retries == 0, -ENOMEM);
        retries = retries.saturating_sub(1);
        let rc = replace(&this, locks, b, matches, |i, tag| {
            let staged = this.staged(i);
            return_if!(!store_key(staged), false);
            some_or_return!(this.move_tag(i), false).store(tag, Release);
            fill(this.value_of(i, tag));
            true
        });
        return_if!(rc != -EAGAIN, rc);
    }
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
        let b = this.shared_bucket(this.key_of(i));
        if scanned > 0 {
            let next = start.wrapping_add(scanned as u64 + 1);
            this.clock.store(next, Relaxed);
        }
        let buckets = this.buckets();
        let bucket = some_or_return!(buckets.get(b), -EINVAL);
        let dst = some_or_return!(buckets.get(dest), -EINVAL);
        let (a, z) = (b % STRIPES, dest % STRIPES);
        let acquire = |idx: usize| locks.get(idx).and_then(|l| l.acquire().ok());
        let _first = some_or_return!(acquire(a.min(z)), -EBUSY);
        let _second = (a != z).then(|| acquire(a.max(z)));
        return_if!(matches!(_second, Some(None)), -EBUSY);
        let pending = |b| this.journal(b).load(Acquire) != 0;
        return_if!(pending(b) || pending(dest) || slot.load() != state, -EAGAIN);
        return_if!(this.find(dst, matches).is_some(), -EAGAIN);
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
pub(crate) unsafe fn next_key(slab: &View<'_, Slab>, key: Key, next_key: Data) -> i32 {
    let this = some_or_return!(unsafe { slab.payload::<Map>() }, -EINVAL as i32);
    return_if!(next_key.is_null() || !this.slots_valid(), -EINVAL as i32);
    let mut tmp = [0u8; 256];
    let key_size = this.key_size as usize;
    let out = tmp.get_mut(..key_size).map_or(next_key, <[u8]>::as_mut_ptr);
    let current = (!key.is_null()).then(|| this.probe(unsafe { ShmSlice::new(key, key_size) }));
    let matches = |i| current.as_ref().is_some_and(|(_, _, test)| test(i));
    let first = current
        .as_ref()
        .and_then(|(hash, ..)| this.find_slot(*hash, matches, |_| {}))
        .map_or(0, |(i, _, _)| i + 1);
    for idx in first..this.max_elements {
        let slot = some_or_return!(this.slot(idx), -ENOENT as i32);
        loop {
            let state = slot.load();
            if !this.visible(idx, state) {
                break;
            }
            let same = matches(idx);
            if !same {
                unsafe { ShmSlice::new(out, key_size) }.copy(this.key_of(idx));
            }
            fence(Acquire);
            if state != slot.load() {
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

pub(crate) struct BloomFilter<'a> {
    pub bits: crate::sys::ShmSlice<'a>,
    pub seed: u32,
    pub nr_hashes: u32,
    pub algo: u8,
}

impl BloomFilter<'_> {
    pub(crate) fn test_bit(&self, hash: u32, set: bool) -> bool {
        let byte = some_or_return!(self.bits.0.get((hash >> 3) as usize), false);
        let bit = 1 << (hash & 7);
        if set {
            byte.fetch_or(bit, Release);
            true
        } else {
            byte.load(Acquire) & bit != 0
        }
    }
}

// Direct-mapped stack rows have one publication word before the frame data.
// Zero is vacant. A claimed row remains invisible through replacement.
pub(crate) type StackTraceMap<'a> = View<'a, Slab>;
const WRITING: u64 = u64::MAX;
fn claim(state: &AtomicU64, current: u64) -> bool {
    current != WRITING
        && state
            .compare_exchange(current, WRITING, AcqRel, Acquire)
            .is_ok()
}

impl View<'_, Slab> {
    #[allow(unsafe_code)]
    fn row(&self, key: u32) -> Option<(&AtomicU64, &[AtomicU64])> {
        return_if!(
            self.plan.ty != crate::map::dispatch::STACK_TRACE || key >= self.plan.entries,
            None
        );
        let stride = 1 + self.plan.size as usize / 8;
        let off = self.offset + key as usize * stride * 8;
        // Each aligned row includes its own state word.
        unsafe { self.slice(off, stride) }?.split_first()
    }
    pub(crate) fn fill_row(&self, id: u32, frames: &[u64], fast: bool, reuse: bool) -> i64 {
        let (state, slot) = some_or_return!(self.row(id), -EINVAL);
        let n = frames.len().min(slot.len());
        let old = state.load(Acquire);
        return_if!(old == WRITING, -EBUSY);
        if old != 0 {
            let equal = || {
                state.load(Acquire) == n as u64 + 1
                    && slot.iter().zip(frames).all(|(v, &f)| v.load(Acquire) == f)
            };
            return_if!(fast || equal(), id.into());
            return_if!(!reuse, -EEXIST);
        }
        return_if!(!claim(state, old), -EBUSY);
        for (i, v) in slot.iter().enumerate() {
            v.store(frames.get(i).copied().unwrap_or(0), Relaxed);
        }
        state.store(n as u64 + 1, Release);
        id as i64
    }
}
pub(crate) fn lookup_row(m: &StackTraceMap, key: u32) -> *mut u64 {
    let (state, slot) = some_or_return!(m.row(key), null_mut());
    match state.load(Acquire) {
        0 | WRITING => null_mut(),
        _ => slot.as_ptr().cast_mut().cast(),
    }
}
#[allow(unsafe_code)]
pub(crate) unsafe fn remove_row(m: &StackTraceMap, key: u32, out: *mut u64) -> i64 {
    let (state, slot) = some_or_return!(m.row(key), -ENOENT);
    let current = state.load(Acquire);
    return_if!(current == 0, -ENOENT);
    return_if!(!claim(state, current), -EBUSY);
    if !out.is_null() {
        // The caller's output may be unaligned and initially uninitialized.
        for (i, v) in slot.iter().enumerate() {
            let word = v.load(Acquire);
            unsafe {
                crate::sys::atomic_store_bytes(out.add(i).cast(), (&raw const word).cast(), 8)
            };
        }
    }
    state.store(0, Release);
    0
}
