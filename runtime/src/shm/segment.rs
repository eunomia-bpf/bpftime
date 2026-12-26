// SPDX-License-Identifier: MIT
//! Segment-relative addresses only. Publish magic after every fixed field is ready.
use super::lock::ShmLock;
pub(crate) use super::lpm_trie::Trie;
use crate::map::Data;
pub(crate) use crate::sys::shm::{close_session, mapped, table, Mapped};
pub use crate::sys::shm::{created, state_mapping};
use crate::sys::{align_up, ShmSlice, View, EINVAL};
use crate::{AsyncRing, AsyncSlot, Handler, LogRing, MapPlan, PerfData, RuntimeConfig};
use core::cell::UnsafeCell;
use core::sync::atomic::{Ordering::*, *};
pub(crate) type Pids = [AtomicI32; 1024];
record! { Slab {
    refs: AtomicU32, seed: u32, state: AtomicU64, offset: usize, locks: usize, plan: MapPlan,
}, Default }

impl Slab {
    #[inline(always)]
    fn valid(&self, len: usize) -> Option<()> {
        let bad = self.offset & 7 != 0 || self.locks > super::hash::STRIPES;
        return_if!(bad, None);
        let hdr = size_of::<Self>().checked_add(self.locks.checked_mul(size_of::<ShmLock>())?)?;
        (self.offset >= hdr && self.plan.bytes <= len.checked_sub(self.offset)?).then_some(())
    }
}

impl Mapped {
    #[inline(always)]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn entry(&self, fd: i32) -> Option<(&Handler, View<'_, Slab>)> {
        let h = self.handler(fd, 1)?;
        Some((h, unsafe { self.slab(h)? }))
    }
    /// The caller keeps the map live or holds its exclusive teardown claim.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn slab(&self, h: &Handler) -> Option<View<'_, Slab>> {
        let base = self.payload::<Slab>(h.offset, h.len)?;
        // Retain the allocation pointer. A pointer derived from &Slab cannot
        // address the aligned locks and payload that follow the header.
        let m = unsafe { View::<Slab>::from_region(base.cast(), h.len, 0)? };
        m.valid(h.len).map(|()| m)
    }
    // Each span includes its length word. Merge free neighbours before splitting.
    // Publish the tail before setting the busy bit so owner death leaves a chain.
    #[allow(unsafe_code)]
    pub fn allocate(&self, bytes: usize, align: usize) -> Option<usize> {
        let size = self.arena.end;
        return_if!(!align.is_power_of_two() || align > size || bytes == 0, None);
        let guard = self.lock.acquire_with_retries(255).ok()?;
        let (mut start, mut end) = (self.arena.start, self.arena.start);
        while let Some(word) = self.word(end) {
            let value = word.load(Acquire) as usize;
            let span = value & !1;
            return_if!(span < 8 || span & 7 != 0 || span > size - end, None);
            end += span;
            if value & 1 != 0 {
                start = end;
                continue;
            }
            let off = align_up(start + 16, align)?;
            let tail = align_up(off.checked_add(bytes)?, 8)?;
            if tail > end {
                continue;
            }
            if tail < end {
                self.word(tail)?.store((end - tail) as u64, Release);
            }
            self.word(start)?
                .store(((tail - start) | 1) as u64, Release);
            self.word(off - 8)?.store(start as u64, Relaxed);
            drop(guard);
            // The busy span is private until publication. Fault in its pages unlocked.
            unsafe { self.offset(off).write_bytes(0, bytes) };
            return Some(off);
        }
        None
    }
}

impl<'a> View<'a, Slab> {
    pub(crate) fn writer(&self) -> Result<super::lock::ShmLockGuard<'_>, i64> {
        Ok(self.locks().first().ok_or(-EINVAL)?.acquire()?)
    }
    pub(crate) fn retain(&self) {
        self.refs.fetch_add(1, AcqRel);
    }
    #[inline(always)]
    pub(crate) fn data(&self) -> Data {
        self.offset(self.offset)
    }
    #[allow(unsafe_code)]
    pub(crate) fn locks(&self) -> &'a [ShmLock] {
        // Reserve initializes exactly this many aligned locks after the header.
        unsafe { self.slice(size_of::<Slab>(), self.locks) }.unwrap_or_default()
    }
    #[allow(unsafe_code)]
    pub(crate) fn bytes(&self) -> ShmSlice<'a> {
        // The published slab extent includes the plan's entire data region.
        unsafe { ShmSlice::new(self.data(), self.plan.bytes) }
    }
    /// The caller selects T from the backend that initialized this payload.
    #[allow(unsafe_code)]
    #[inline(always)]
    pub(crate) unsafe fn payload<T>(&self) -> Option<View<'a, T>> {
        unsafe { View::from_region(self.data(), self.plan.bytes, 0) }
    }
}

// The table geometry alone cannot detect incompatible out-of-line payloads.
// Bump the seed for format changes that preserve sizes and alignments.
pub(crate) const MAGIC: u64 = {
    use core::alloc::Layout;
    let mut rest: &[Layout] = &[
        Layout::new::<Header>(),
        Layout::new::<Handler>(),
        Layout::new::<Slab>(),
        Layout::new::<MapPlan>(),
        Layout::new::<super::hash::Map>(),
        Layout::new::<Trie>(),
        Layout::new::<super::ring::Claims>(),
        Layout::new::<PerfData>(),
        Layout::new::<AsyncRing>(),
        Layout::new::<AsyncSlot>(),
    ];
    let mut tag = 0x42504654494d4508_u64;
    while let [l, tail @ ..] = rest {
        tag = (tag ^ l.size() as u64).wrapping_mul(0x100000001b3);
        tag = (tag ^ l.align() as u64).wrapping_mul(0x100000001b3);
        rest = tail;
    }
    tag
};
// The status words and Handler entries follow the fixed header.
record! { Header {
    magic: AtomicU64, size: usize, first: usize, lock: ShmLock, epoch: AtomicU64,
    config: UnsafeCell<RuntimeConfig>, log: LogRing,
    clients: Pids, servers: Pids, cpus: u32, managed: AtomicBool,
    page: usize, vcpu: [ShmLock;1024], names: [Spill;32], count: AtomicUsize, ring: AtomicUsize,
} }
record! { Spill { state: AtomicU32, name: UnsafeCell<[core::ffi::c_char;2048]> } }
pub fn bounds(addr: u64, n: u64) -> bool {
    let (p, len) = some_or_return!(state_mapping(), false);
    let off = addr.wrapping_sub(p as u64);
    off <= len as u64 && n <= len as u64 - off
}
pub(crate) fn layout(n: usize) -> usize {
    size_of::<Header>() + n * (size_of::<AtomicU64>() + size_of::<Handler>())
}
impl Header {
    #[allow(unsafe_code)]
    pub fn config(&self) -> &RuntimeConfig {
        // Only the creator writes config, before release-publishing magic.
        unsafe { &*self.config.get() }
    }
    pub fn vcpus(&self) -> &[ShmLock] {
        self.vcpu.get(..self.cpus as usize).unwrap_or_default()
    }
}
#[cfg(test)]
pub fn allocate(bytes: usize, align: usize) -> Option<*mut u8> {
    let m = mapped()?;
    Some(m.offset(m.allocate(bytes, align)?))
}
pub fn deallocate(p: *mut u8) {
    let Some(h) = mapped() else { return };
    let off = p.addr().wrapping_sub(h.offset(0).addr());
    return_if!(off < h.arena.start + 16 || off >= h.arena.end);
    let _guard = some_or_return!(h.lock.acquire_with_retries(255).ok());
    let owner = some_or_return!(h.word(off - 8)).load(Relaxed) as usize;
    if let Some(w) = h.word(owner) {
        w.store(w.load(Acquire) & !1, Release);
    }
}
// Prefer vacant slots. Only a locked slot marked executing by a dead
// collector may be reclaimed on the second pass. Queued work stays live.
pub fn claim(hint: &core::cell::Cell<u32>) -> Option<(i32, i32)> {
    let s = crate::sys::shm::ring()?;
    if hint.get() == 0 {
        hint.set(s.prod_seed.fetch_add(1, Relaxed).wrapping_add(1));
    }
    let start = hint.replace(hint.get().wrapping_add(1));
    super::ring::scan(start as usize, s.capacity as usize).find_map(|(idx, reclaim)| {
        let idx = idx as u32;
        let (lock, ready, executing) = s.flags(idx)?;
        let available = || ready.load(Acquire) == 0 || reclaim && executing.load(Relaxed) != 0;
        let guard = available().then(|| lock.take_if(available)).flatten()?;
        if ready.load(Acquire) != 0 {
            executing.store(0, Relaxed);
            ready.store(0, Release);
            s.dead_skipped.fetch_add(1, Relaxed);
        }
        core::mem::forget(guard);
        Some((idx as i32, s.real_ncpu.wrapping_add(idx) as i32))
    })
}

#[test]
fn slab_rejects_corrupt_lock_count_without_overflow() {
    let base = size_of::<Slab>().next_multiple_of(8);
    let mut s = Slab {
        offset: base,
        ..Default::default()
    };
    assert!(s.valid(base).is_some());
    assert!(s.valid(base - 1).is_none());
    for locks in [super::hash::STRIPES + 1, usize::MAX] {
        s.locks = locks;
        assert!(s.valid(usize::MAX).is_none());
    }
    s.locks = 1;
    assert!(s.valid(base + size_of::<ShmLock>()).is_none());
    s.offset = (base + size_of::<ShmLock>()).next_multiple_of(8);
    s.plan.bytes = 16;
    assert!(s.valid(s.offset + 15).is_none());
    assert!(s.valid(s.offset + 16).is_some());
    s.offset += 1;
    assert!(s.valid(s.offset + 16).is_none());
}
