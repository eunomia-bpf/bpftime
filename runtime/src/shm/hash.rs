//! Fixed-slot chains. Only full LRU replacement can touch two stripes.
//! Immutable geometry, atomic control words and bounded key/value spans.

use crate::map::Data;
use crate::sys::{Input, ShmSlice, View, E2BIG, EBUSY, EEXIST, EINVAL, ENOENT, ENOMEM};
use crate::Slab;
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
        self.next_idx.store(bucket.head_idx.load(Relaxed), Relaxed);
        self.store(tag | SLOT_FILLED);
        bucket.head_idx.store(i, Release);
    }
    fn unlink(&self, bucket: &Bucket, link: &AtomicU32) {
        link.store(self.next_idx.load(Relaxed), Release);
        bucket.del_gen.fetch_add(1, Release);
    }
    fn touch(&self, mark: bool) {
        let state = &self.state;
        let old = state.load(Relaxed);
        return_if!(!mark || old & (TOUCHED | 3) != SLOT_FILLED);
        let _ = state.compare_exchange(old, old | TOUCHED, Relaxed, Relaxed);
    }
}
// The high half of first tags bitmap scans. Each stripe journals one
// link change (slot + 1, bucket) or partial per-CPU write (slot + 1, offset).
record! { Map {
    key_size:u32, value_size:u32, num_buckets:u32, max_elements:u32, lru:u32,
    clock:AtomicU64, slots_offset:usize, val_offset:usize, elem_stride:usize, bank_size:usize,
    first:AtomicU64, pending:[AtomicU64;STRIPES], slice_size:[AtomicU32;STRIPES],
} }
fn hash_words(len: usize, words: impl Iterator<Item = [u8; 8]>) -> u64 {
    words.fold(0x9e37_79b9_7f4a_7c15u64 ^ len as u64, |h, w| {
        crate::sys::os::mix((h ^ u64::from_ne_bytes(w)).wrapping_add(0x9e37_79b9_7f4a_7c15))
    })
}
pub fn hash_bytes(key: &[u8]) -> u64 {
    hash_words(key.len(), Input::Local(key).blocks())
}
// Keep the chunk iterator off the short-key probe path.
#[inline(never)]
fn wide_eq(a: Input, b: Input) -> bool {
    a.blocks::<8>().eq(b.blocks())
}
// Keep the first word for the whole probe. Short keys need no second
// read or tail comparison, even when a lookup retries after slot reuse.
struct Probe<'a>(Input<'a>, [u8; 8]);
impl<'a> Probe<'a> {
    #[inline(always)]
    fn new(key: Input<'a>) -> (u64, Self) {
        let len = key.len();
        if (1..=8).contains(&len) {
            let word = key.word();
            (hash_words(len, core::iter::once(word)), Self(key, word))
        } else {
            (hash_words(len, key.blocks()), Self(key, [0; 8]))
        }
    }
    #[inline(always)]
    fn matches(&self, other: ShmSlice) -> bool {
        // Probes always use key_size. slots_valid covers aligned 4/8-byte loads.
        return_if!(self.0.len() <= 8, other.input().word() == self.1);
        wide_eq(other.input(), self.0)
    }
}
impl<'a> View<'a, Map> {
    #[inline(always)]
    pub(crate) fn slots_valid(&self) -> bool {
        let span = self.elem_stride.saturating_mul(self.max_elements as usize);
        self.slots_offset >= size_of::<Map>()
            && (self.slots_offset | self.elem_stride) & 7 == 0
            && size_of::<Slot>() + self.key_size as usize <= self.elem_stride
            && self.slots_offset.saturating_add(span) <= self.len()
    }
    #[inline(always)]
    fn buckets(&self) -> &[Bucket] {
        self.slice(size_of::<Map>(), self.num_buckets as usize)
            .unwrap_or_default()
    }
    #[inline(always)]
    fn bitmap(&self) -> &[AtomicU64] {
        // SAFETY: the aligned bitmap immediately follows the fixed bucket table.
        let start = size_of::<Map>() + self.num_buckets as usize * size_of::<Bucket>();
        let words = (self.max_elements as usize).div_ceil(64);
        self.slice(start, words).unwrap_or_default()
    }
    #[inline(always)]
    fn slot(&self, i: u32) -> Option<&Slot> {
        return_if!(i >= self.max_elements, None);
        // All callers validate the aligned slot extent before walking the chain.
        self.slice(self.slot_offset(i), 1)?.first()
    }
    fn shared_bucket(&self, key: ShmSlice) -> usize {
        self.bucket_index(hash_words(key.0.len(), key.input().blocks()))
    }
    // Replay only the modified CPU slice, preserving live pointers on other CPUs.
    fn finish_slice(&self, i: u32, state: u32, off: usize, size: usize) {
        let src = self.value_of(i, state ^ BANK).range(0, size);
        self.value_of(i, state).range(off, size).copy(src.input());
    }
    #[inline(always)]
    fn slot_offset(&self, i: u32) -> usize {
        self.slots_offset + i as usize * self.elem_stride
    }
    #[inline(always)]
    fn bytes(&self, off: usize, n: usize) -> ShmSlice<'a> {
        // All offsets follow the aligned map header and the validated slot geometry.
        ShmSlice(self.slice(off, n).unwrap_or_default())
    }
    #[inline(always)]
    fn key_of(&self, idx: u32) -> ShmSlice<'a> {
        let off = self.slot_offset(idx) + size_of::<Slot>();
        self.bytes(off, self.key_size as usize)
    }
    #[inline(always)]
    fn value_of(&self, idx: u32, state: u32) -> ShmSlice<'a> {
        let bank = usize::from(state & BANK != 0) * self.bank_size;
        let off = self.slot_offset(idx) + self.val_offset + bank;
        self.bytes(off, self.value_size as usize)
    }
    fn staged(&self, i: u32) -> ShmSlice<'a> {
        let off = self.slot_offset(i) + self.elem_stride - self.val_offset;
        self.bytes(off, self.key_size as usize)
    }
    fn move_tag(&self, i: u32) -> Option<&AtomicU32> {
        self.slice(self.slot_offset(i) + self.elem_stride - 8, 1)?
            .first()
    }
    fn publish_move(&self, dest: &Bucket, i: u32, slot: &Slot) {
        return_if!(i >= self.max_elements || self.lru == 0);
        let tag = some_or_return!(self.move_tag(i)).load(Acquire);
        slot.store(tag | SLOT_WRITING);
        self.key_of(i).copy(self.staged(i).input());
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
        for (word_idx, word) in self.bitmap().iter().enumerate().skip(first as u32 as usize) {
            let mut bits = word.load(Acquire);
            if bits == 0 {
                let old = (first & TAG_MASK) | word_idx as u64;
                let _ = self.first.compare_exchange(old, old + 1, Relaxed, Relaxed);
            }
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                let idx = word_idx as u32 * 64 + bit;
                let slot = self.slot(idx)?;
                let state = &slot.state;
                let old = state.load(Acquire);
                if old & 3 != SLOT_FREE {
                    continue;
                }
                self.journal(b).store(record(idx, b), Release);
                let tag = Slot::next_tag(old, b);
                let cas = state.compare_exchange(old, tag | SLOT_WRITING, AcqRel, Relaxed);
                if cas.is_ok() {
                    word.fetch_and(!(1 << bit), Relaxed);
                    return Some((idx, tag, slot));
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
    // A writer holds the stripe. Lock-free readers validate the outgoing link
    // or copied value against the slot state, and misses against del_gen.
    #[inline(always)]
    fn search<'b, T>(
        &'b self,
        bucket: &'b Bucket,
        reader: bool,
        visit: impl Fn(Link<'b>, u32) -> Option<T>,
    ) -> Option<T> {
        'retry: loop {
            let generation = reader.then(|| bucket.del_gen.load(Acquire));
            let mut link = &bucket.head_idx;
            let mut idx = link.load(Acquire);
            for _ in 0..self.max_elements {
                let Some(slot) = self.slot(idx) else { break };
                let state = if reader { slot.load() } else { 0 };
                if reader && state & 3 != SLOT_FILLED {
                    continue 'retry;
                }
                let hit = visit((link, idx, slot), state);
                if hit.is_none() {
                    link = &slot.next_idx;
                    idx = link.load(Acquire);
                }
                if reader {
                    fence(Acquire);
                    if state != slot.load() {
                        continue 'retry;
                    }
                }
                return_if!(hit.is_some(), hit);
            }
            let generation = generation?;
            fence(Acquire);
            return_if!(generation == bucket.del_gen.load(Relaxed), None);
        }
    }
    fn link(&self, b: usize, i: u32) -> Option<&AtomicU32> {
        let bucket = self.buckets().get(b)?;
        self.search(bucket, false, |e, _| (e.1 == i).then_some(e.0))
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
            let take = || {
                locks
                    .get(peer)
                    .and_then(super::lock::ShmLock::take)
                    .ok_or(-EBUSY)
            };
            let _peer = (peer != stripe).then(take).transpose()?;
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
}
// Pure geometry calculation separated from the raw reservation write.
pub(crate) fn layout(plan: &crate::MapPlan) -> Result<([u32; 5], [usize; 5]), i32> {
    let (cnt, ksz) = (plan.entries as usize, plan.key as usize);
    let (vsz, lim, ovf) = (plan.width(plan.slots), u32::MAX as usize, -E2BIG as i32);
    return_if!(cnt > lim / 2 || ksz.max(vsz) > lim, Err(ovf));
    let bkts = cnt.checked_next_power_of_two().unwrap_or(1);
    // Key and value sizes are bounded by u32::MAX above.
    let (key, bank) = (8 + ksz.next_multiple_of(8), vsz.next_multiple_of(8));
    let single = !plan.lru && matches!(vsz, 1 | 2 | 4 | 8);
    let stride = key * (1 + plan.lru as usize) + bank * (2 - single as usize);
    let slots = size_of::<Map>() + (bkts + cnt.div_ceil(64)) * 8;
    let data = cnt.checked_mul(stride).ok_or(ovf)?;
    let total = slots.checked_add(data).ok_or(ovf)?;
    let dims = [ksz, vsz, plan.lru as usize, bkts, cnt].map(|val| val as u32);
    Ok((dims, [slots, key, stride, bank, total]))
}
// Geometry is validated once at creation, then immutable in shared memory.
// The allocator zeroed all counters and journals in the private reservation.
pub(crate) fn init(map: &mut Map, dims: [u32; 5], offs: [usize; 5]) {
    (map.key_size, map.value_size, map.lru) = (dims[0], dims[1], dims[2]);
    (map.num_buckets, map.max_elements) = (dims[3], dims[4]);
    (map.slots_offset, map.val_offset) = (offs[0], offs[1]);
    (map.elem_stride, map.bank_size) = (offs[2], offs[3]);
}
pub(crate) fn init_tables(view: Option<View<'_, Map>>) -> i32 {
    let view = some_or_return!(view, -EINVAL as i32);
    for bkt in view.buckets() {
        bkt.head_idx.store(END_IDX, Relaxed);
    }
    let cnt = view.max_elements as usize;
    for (idx, word) in view.bitmap().iter().enumerate() {
        word.store(u64::MAX >> (64 - (cnt - idx * 64).min(64)), Relaxed);
    }
    0
}
#[cfg(test)]
pub(crate) fn count(slab: &View<'_, crate::Slab>) -> u64 {
    let m = some_or_return!(slab.payload::<Map>(), 0);
    return_if!(!m.slots_valid(), 0);
    (0..m.max_elements)
        .filter(|&i| m.slot(i).is_some_and(|slot| m.visible(i, slot.load())))
        .count() as u64
}
impl View<'_, Map> {
    #[inline(always)]
    pub(crate) fn lookup_entry(&self, key: Input, out: Option<ShmSlice>, mark: bool) -> Data {
        let (hash, probe) = Probe::new(key);
        let bucket = some_or_return!(self.buckets().get(self.bucket_index(hash)), Data::default());
        let found = self.search(bucket, true, |(_, idx, slot), state| {
            return_if!(!probe.matches(self.key_of(idx)), None);
            let src = self.value_of(idx, state);
            if let Some(dst) = out {
                dst.copy(src.input());
            }
            Some((slot, src))
        });
        let (slot, value) = some_or_return!(found, Data::default());
        slot.touch(mark && self.lru != 0);
        value.ptr()
    }
    #[inline(always)]
    pub(crate) fn mutate<'this>(
        &'this self,
        locks: &Stripes,
        key: Input<'_>,
        change: Option<(Input<'_>, u64)>,
        prev: Option<ShmSlice<'_>>,
        (offset, size): (usize, usize),
        sys: bool,
    ) -> i64 {
        let value_size = self.value_size as usize;
        let (hash, probe) = Probe::new(key);
        let b = self.bucket_index(hash);
        // A caller may change a wide key after we select the stripe. Check the
        // exact words published before linking the slot into the bucket.
        let store_key = |dst: ShmSlice| {
            if key.len() <= 8 {
                dst.store(&probe.1);
                return true;
            }
            dst.copy(key);
            hash_words(dst.0.len(), dst.input().blocks()) == hash
        };
        let log = self.journal(b);
        let lock = some_or_return!(locks.get(b % STRIPES), -EINVAL);
        let bucket = some_or_return!(self.buckets().get(b), -EINVAL);
        let hit_key = |ent: Link<'this>, _| probe.matches(self.key_of(ent.1)).then_some(ent);
        let mut retries = 3u8;
        'retry: loop {
            let guard = status!(lock.acquire_stripe(&bucket.del_gen, sys));
            if log.load(Acquire) != 0 {
                status!(self.recover(locks, b));
            }
            let hit = self.search(bucket, false, hit_key);
            let Some((value, flags)) = change else {
                let (link, idx, slot) = some_or_return!(hit, -ENOENT);
                if let Some(dst) = prev {
                    dst.copy(self.value_of(idx, slot.load()).input());
                }
                log.store(record(idx, b), Release);
                slot.unlink(bucket, link);
                self.free_slot(idx, slot);
                log.store(0, Release);
                return 0;
            };
            if let Some((_, idx, slot)) = hit {
                return_if!(flags == 1, -EEXIST);
                let state = slot.load();
                if let Some(dst) = prev {
                    dst.copy(self.value_of(idx, state).range(offset, size).input());
                }
                if matches!(size, 1 | 2 | 4 | 8) || size < value_size && size < 8 {
                    // Publish an odd-sized CPU slice as one zero-padded stride.
                    let width = if size.is_power_of_two() { size } else { 8 };
                    let dst = self.value_of(idx, state).range(offset, width);
                    dst.store(&value.word());
                } else {
                    let next = state.wrapping_add(GENERATION) ^ BANK;
                    self.value_of(idx, next).range(0, size).copy(value);
                    if size == value_size {
                        slot.store(next);
                    } else {
                        // Recovery metadata must never alias a previously returned value.
                        self.slice_size[b % STRIPES].store(size as u32, Relaxed);
                        log.store(SLICE | record(idx, offset), Release);
                        self.finish_slice(idx, state, offset, size);
                        log.store(0, Release);
                    }
                }
                slot.touch(self.lru != 0);
                return 0;
            }
            return_if!(flags == 2, -ENOENT);
            let fill = |dst: ShmSlice| {
                if size < value_size {
                    dst.clear();
                }
                dst.range(offset, size).copy(value);
            };
            if let Some((claim, tag, slot)) = self.alloc_slot(b) {
                fill(self.value_of(claim, tag));
                let ok = store_key(self.key_of(claim));
                if ok {
                    slot.publish(bucket, claim, tag)
                } else {
                    self.free_slot(claim, slot)
                }
                log.store(0, Release);
                return if ok { 0 } else { -EBUSY };
            }
            // Drop the insertion guard before selecting the LRU victim stripe.
            drop(guard);
            // A different stripe can be the first writer to need the orphan.
            // Never wait for an unrelated live owner.
            if locks.iter().enumerate().any(|(idx, lk)| {
                self.journal(idx).load(Acquire) != 0
                    && lk
                        .take()
                        .is_some_and(|_| self.recover(locks, idx) == Ok(true))
            }) {
                continue;
            }
            return_if!(self.lru == 0, -E2BIG);
            return_if!(!sys && retries == 0, -ENOMEM);
            retries = retries.saturating_sub(1);
            let n = self.max_elements as usize;
            let start = self.clock.fetch_add(1, Relaxed);
            for scanned in 0..2 * n {
                let i = ((start as usize).wrapping_add(scanned) % n) as u32;
                let slot = some_or_return!(self.slot(i), -EINVAL);
                let state = slot.load();
                let recent = scanned < n && slot.state.fetch_and(!TOUCHED, Relaxed) & TOUCHED != 0;
                if state & 3 != SLOT_FILLED || recent {
                    continue;
                }
                let src = self.shared_bucket(self.key_of(i));
                let next_clk = start.wrapping_add(scanned as u64 + 1);
                if scanned > 0 {
                    self.clock.store(next_clk, Relaxed);
                }
                let from = some_or_return!(self.buckets().get(src), -EINVAL);
                let (src_stripe, dst_stripe) = (src % STRIPES, b % STRIPES);
                let take = |idx: usize| locks.get(idx)?.acquire_for_call(sys).ok();
                let _first = some_or_return!(take(src_stripe.min(dst_stripe)), -EBUSY);
                let _second = (src_stripe != dst_stripe).then(|| take(src_stripe.max(dst_stripe)));
                return_if!(matches!(_second, Some(None)), -EBUSY);
                let source = self.journal(src);
                let pending = source.load(Acquire) != 0 || log.load(Acquire) != 0;
                let absent = self.search(bucket, false, hit_key).is_none();
                let valid = !pending && slot.load() == state && absent;
                let Some(link) = valid.then(|| self.link(src, i)).flatten() else {
                    continue 'retry;
                };
                let tag = Slot::next_tag(state, b) | (!state & BANK);
                return_if!(!store_key(self.staged(i)), -EBUSY);
                some_or_return!(self.move_tag(i), -EBUSY).store(tag, Release);
                fill(self.value_of(i, tag));
                let move_id = MOVE | record(i, src);
                source.store(move_id, Release);
                log.store(move_id, Release);
                slot.unlink(from, link);
                self.publish_move(bucket, i, slot);
                source.store(0, Release);
                log.store(0, Release);
                return 0;
            }
            return -ENOMEM;
        }
    }
    pub(crate) fn next_key(&self, current: Option<Input<'_>>, out: ShmSlice<'_>) -> i32 {
        let mut tmp = [0u8; 256];
        let n = self.key_size as usize;
        let (hash, probe) = current.map(Probe::new).unzip();
        let matches = |i| probe.as_ref().is_some_and(|p| p.matches(self.key_of(i)));
        let first = hash
            .and_then(|h| self.buckets().get(self.bucket_index(h)))
            .and_then(|b| self.search(b, true, |(_, i, _), _| matches(i).then_some(i + 1)))
            .unwrap_or(0);
        for idx in first..self.max_elements {
            let slot = some_or_return!(self.slot(idx), -ENOENT as i32);
            let visible = || Some(slot.load()).filter(|&s| self.visible(idx, s));
            while let Some(state) = visible() {
                let same = matches(idx);
                if !same {
                    let src = self.key_of(idx).input();
                    if let Some(buf) = tmp.get_mut(..n) {
                        src.read(0, buf);
                    } else {
                        out.copy(src);
                    }
                }
                fence(Acquire);
                if state != slot.load() {
                    continue;
                }
                if same {
                    break;
                }
                if let Some(buf) = tmp.get(..n) {
                    out.store(buf);
                }
                return 0;
            }
        }
        -ENOENT as i32
    }
}

// Two hash blocks (24 bytes) keep successive reads on the same eight-byte alignment.
// Jenkins lookup3: the last block is zero-padded and skips the mixing round.
fn jhash(chunks: impl Iterator<Item = [u8; 24]>, mut len: u32, seed: u32) -> u32 {
    let mut a = 0xdeadbeefu32.wrapping_add(len).wrapping_add(seed);
    let (mut b, mut c) = (a, a);
    'input: for chunk in chunks {
        for block in chunk.as_chunks::<12>().0 {
            let words = block.as_chunks::<4>().0;
            a = a.wrapping_add(u32::from_le_bytes(words[0]));
            b = b.wrapping_add(u32::from_le_bytes(words[1]));
            c = c.wrapping_add(u32::from_le_bytes(words[2]));
            if len <= 12 {
                break 'input;
            }
            len -= 12;
            // Each step rotates the three accumulators. Six steps restore their order.
            for shift in [4, 6, 8, 16, 19, 4] {
                let mixed = a.wrapping_sub(c) ^ c.rotate_left(shift);
                (a, b, c) = (b, c.wrapping_add(b), mixed);
            }
        }
    }
    for shift in [14, 11, 25, 16, 4, 14, 24] {
        let mixed = (c ^ b).wrapping_sub(b.rotate_left(shift));
        (a, b, c) = (b, mixed, a);
    }
    b
}

pub(crate) struct BloomFilter<'a> {
    pub bits: crate::sys::ShmSlice<'a>,
    pub seed: u32,
    pub nr_hashes: u32,
    pub algo: u8,
}

impl BloomFilter<'_> {
    pub(crate) fn bits_needed(entries: u32, hashes: u32) -> u64 {
        let scaled = (entries as u64 * hashes as u64).saturating_mul(7) / 5;
        scaled.clamp(64, 1 << 31).next_power_of_two()
    }
    pub(crate) fn test_bit(&self, hash: u32, set: bool) -> bool {
        let byte = some_or_return!(self.bits.0.get((hash >> 3) as usize), false);
        let bit = 1 << (hash & 7);
        if set {
            byte.fetch_or(bit, Release);
        }
        set || byte.load(Acquire) & bit != 0
    }
    pub(crate) fn apply(&self, value: Input, flags: Option<u64>) -> i64 {
        return_if!(flags.unwrap_or(0) != 0 || self.bits.0.is_empty(), -EINVAL);
        let (len, input) = (value.len() as u32, value.snapshot::<24>());
        for i in 0..self.nr_hashes {
            let chunks = input.clone();
            let hash = if self.algo != 0 {
                jhash(chunks, len, self.seed.wrapping_add(i))
            } else {
                let mut h = self.seed.wrapping_add(i.wrapping_mul(0x9e3779b9));
                for byte in chunks.flatten().take(len as usize) {
                    h = h.wrapping_mul(33).wrapping_add(byte as u32);
                }
                h = (h ^ (h >> 16)).wrapping_mul(0x85ebca6b);
                h = (h ^ (h >> 13)).wrapping_mul(0xc2b2ae35);
                h ^ (h >> 16)
            } & (self.bits.0.len() as u32 * 8 - 1);
            return_if!(!self.test_bit(hash, flags.is_some()), -ENOENT);
        }
        0
    }
}

// Direct-mapped stack rows have one publication word before the frame data.
// Zero is vacant. A claimed row remains invisible through replacement.
pub(crate) type StackTraceMap<'a> = View<'a, Slab>;
const WRITING: u64 = u64::MAX;
fn claim(word: &AtomicU64, cur: u64) -> bool {
    cur != WRITING && word.compare_exchange(cur, WRITING, AcqRel, Acquire).is_ok()
}

impl View<'_, Slab> {
    fn row(&self, key: u32) -> Option<(&AtomicU64, &[AtomicU64])> {
        let valid = self.plan.ty == crate::map::dispatch::STACK_TRACE && key < self.plan.entries;
        return_if!(!valid, None);
        let stride = 1 + self.plan.size as usize / 8;
        // Each aligned row includes its own state word.
        self.slice(self.offset + key as usize * stride * 8, stride)?
            .split_first()
    }
    pub(crate) fn fill_row(&self, id: u32, frames: &[u64], fast: bool, reuse: bool) -> i64 {
        let (state, slot) = some_or_return!(self.row(id), -EINVAL);
        let n = frames.len().min(slot.len());
        let old = state.load(Acquire);
        return_if!(old == WRITING, -EBUSY);
        if old != 0 {
            let equal = || slot.iter().zip(frames).all(|(v, &f)| v.load(Acquire) == f);
            return_if!(fast || old == n as u64 + 1 && equal(), id.into());
            return_if!(!reuse, -EEXIST);
        }
        return_if!(!claim(state, old), -EBUSY);
        for (idx, word) in slot.iter().enumerate() {
            word.store(frames.get(idx).copied().unwrap_or(0), Relaxed);
        }
        state.store(n as u64 + 1, Release);
        id as i64
    }
}
pub(crate) fn lookup_row(m: &StackTraceMap, key: u32) -> *mut u64 {
    let (state, slot) = some_or_return!(m.row(key), Default::default());
    let dead = matches!(state.load(Acquire), 0 | WRITING);
    return_if!(dead, Default::default());
    slot.as_ptr().cast_mut().cast()
}
pub(crate) fn remove_row(m: &StackTraceMap, key: u32, out: Option<ShmSlice<'_>>) -> i64 {
    let (state, slot) = some_or_return!(m.row(key), -ENOENT);
    let current = state.load(Acquire);
    return_if!(current == 0, -ENOENT);
    return_if!(!claim(state, current), -EBUSY);
    if let Some(dst) = out {
        // The caller's output may be unaligned and initially uninitialized.
        for (i, v) in slot.iter().enumerate() {
            dst.range(i * 8, 8).store(&v.load(Acquire).to_ne_bytes());
        }
    }
    state.store(0, Release);
    0
}
