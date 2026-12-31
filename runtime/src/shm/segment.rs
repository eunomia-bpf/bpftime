// SPDX-License-Identifier: MIT
//! Segment-relative addresses only. Publish magic after every fixed field is ready.
use super::lock::{ShmLock, MAX_TRYLOCK_ATTEMPTS};
pub(crate) use super::lpm_trie::Trie;
use super::session;
use crate::map::Data;
pub use crate::sys::shm::{contains as bounds, state_mapping};
use crate::sys::{align_up, shm, ShmSlice, View, EINVAL};
use crate::{AsyncRing, AsyncSlot, Handler, LogRing, MapPlan, PerfData, RuntimeConfig};
use core::cell::UnsafeCell;
use core::sync::atomic::{Ordering::*, *};
pub(crate) type Pids = [AtomicI32; 1024];
pub(crate) type Mapped = shm::Region<Header, Handler, AsyncRing>;
pub(super) static SESSION: shm::LiveSlot<Header, Handler, AsyncRing> = shm::LiveSlot::new();
#[inline(always)]
pub(crate) fn mapped() -> Option<&'static Mapped> {
    SESSION.get()
}
/// Requires quiescence, including all borrows, leases and concurrent startup.
#[allow(unsafe_code)]
pub unsafe fn close_session() {
    unsafe { SESSION.close() };
}
pub fn created() -> bool {
    mapped().is_some_and(|seg| seg.created)
}
pub(crate) fn table() -> super::handler_manager::Slots<'static> {
    mapped().map_or(&[], |seg| seg.table)
}
fn valid_queue(view: &View<AsyncRing>) -> bool {
    let cap = view.capacity;
    let need = AsyncRing::size(cap as usize, view.max_stack_bytes as usize);
    cap.is_power_of_two() && cap <= 512 && view.mask == cap - 1 && need <= view.len()
}
#[allow(unsafe_code)]
pub(super) fn open_mapped(mode: i32, name: &[u8], cfg: RuntimeConfig) -> Result<Mapped, i32> {
    let mut buf = [0; 265];
    let path = session::path(&mut buf, name)?;
    let bytes = (cfg.shm_memory_size as usize) << 20;
    let (region, created) = shm::open(path, mode, bytes, size_of::<Header>() + 8)?;
    let (len, page) = (region.len, crate::sys::os::getpagesize() as usize);
    let build = || {
        // Header is zero-valid on creation; openers validate magic before trusting layout.
        let hdr = unsafe { region.ptr.cast::<Header>().as_ref() };
        if created {
            let cnt = (cfg.max_fd_count + 1) & !1;
            hdr.count.store(cnt, Relaxed);
            hdr.first.store(layout(cnt), Relaxed);
            hdr.size.store(len, Relaxed);
            hdr.page.store(page, Relaxed);
            hdr.cpus
                .store(crate::bpftime_possible_cpus() as u32, Relaxed);
            // Exclusive creator initializes `config` before release-publishing `magic`.
            unsafe { hdr.config.get().write(cfg) };
        }
        return_if!(!created && hdr.magic.load(Acquire) != MAGIC, None);
        let (cnt, first) = (hdr.count.load(Acquire), hdr.first.load(Relaxed));
        let bad = hdr.size.load(Relaxed) != len
            || hdr.page.load(Relaxed) != page
            || hdr.cpus.load(Relaxed) > 1024
            || cnt > 1048576;
        let bad_tbl = cnt & 1 != 0 || first != layout(cnt) || first > len - 8;
        return_if!(bad || bad_tbl, None);
        let mut seg = unsafe { Mapped::new(region, created, cnt, first) };
        if seg.created {
            let vcpus_ok = || seg.vcpus().iter().all(|lk| unsafe { lk.init() });
            return_if!(!unsafe { seg.lock.init() } || !vcpus_ok(), None);
            let arena_len = (seg.arena.len() & !7) as u64;
            seg.word(seg.arena.start)?.store(arena_len, Release);
            let (cpus, cfg) = (seg.cpus.load(Relaxed), seg.config());
            let stack = cfg.async_tail_call_stack_size;
            let raw = cfg.async_tail_call_rules.map(|c| c as u8);
            let spec = raw.split(|&byte| byte == 0).next().unwrap_or_default();
            let mut rules = session::rules(spec).peekable();
            if rules.peek().is_some() {
                let cnt = 1usize << cfg.async_tail_call_queue_size.clamp(16, 512).ilog2();
                let off = seg.allocate(AsyncRing::size(cnt, stack as usize), 8)?;
                let (hdr, slots) = unsafe { seg.init_queue::<AsyncSlot>(off, cnt)? };
                hdr.init((cpus, cnt as u32, stack), rules);
                return_if!(!slots.iter().all(|slot| unsafe { slot.lock.init() }), None);
                seg.ring.store(off, Relaxed);
            }
        }
        let ok = unsafe { seg.attach_queue(seg.ring.load(Acquire), valid_queue) };
        return_if!(!ok, None);
        if seg.created {
            seg.magic.store(MAGIC, Release);
        }
        Some(seg)
    };
    shm::or_unlink(path, created, build())
}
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
#[allow(unsafe_code)]
impl Mapped {
    #[inline(always)]
    pub(crate) fn entry(&self, fd: i32) -> Option<(&Handler, View<'_, Slab>)> {
        self.handler(fd, 1)
            .and_then(|ent| Some((ent, self.slab(ent)?)))
    }
    /// The caller keeps the map live or holds its exclusive teardown claim.
    #[inline(always)]
    pub(crate) fn slab(&self, ent: &Handler) -> Option<View<'_, Slab>> {
        let base = self.payload::<u8>(ent.offset, ent.len)?;
        // Retain the allocation pointer. A pointer derived from &Slab cannot
        // address the aligned locks and payload that follow the header.
        unsafe { View::<Slab>::from_region(base, ent.len, 0) }
            .filter(|view| view.valid(ent.len).is_some())
    }
    // Each span includes its length word. Merge free neighbours before splitting.
    // Publish the tail before setting the busy bit so owner death leaves a chain.
    pub fn allocate(&self, bytes: usize, align: usize) -> Option<usize> {
        let size = self.arena.end;
        return_if!(!align.is_power_of_two() || align > size || bytes == 0, None);
        let guard = self.lock.acquire_with_retries(MAX_TRYLOCK_ATTEMPTS).ok()?;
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
            self.arena_slice(off, bytes)?.clear();
            return Some(off);
        }
        None
    }
}
impl<'a> View<'a, Slab> {
    pub(crate) fn writer(&self, from_syscall: bool) -> Result<super::lock::ShmLockGuard<'_>, i64> {
        let lock = self.locks().first().ok_or(-EINVAL)?;
        Ok(lock.acquire_for_call(from_syscall)?)
    }
    #[inline(always)]
    pub(crate) fn data(&self) -> Data {
        self.offset(self.offset)
    }
    pub(crate) fn locks(&self) -> &'a [ShmLock] {
        // Reserve initializes exactly this many aligned locks after the header.
        self.slice(size_of::<Slab>(), self.locks)
            .unwrap_or_default()
    }
    pub(crate) fn bytes(&self) -> ShmSlice<'a> {
        // The published slab extent includes the plan's entire data region.
        ShmSlice(self.slice(self.offset, self.plan.bytes).unwrap_or_default())
    }
    /// The caller selects T from the backend that initialized this payload.
    #[inline(always)]
    pub(crate) fn payload<T: shm::ShmPod>(&self) -> Option<View<'a, T>> {
        self.subview(self.offset, self.plan.bytes)
    }
}
#[allow(unsafe_code)]
const _: () = {
    use super::{hash::*, lpm_trie::*};
    unsafe impl shm::ShmPod for Bucket {}
    unsafe impl shm::ShmPod for Map {}
    unsafe impl shm::ShmPod for Slot {}
    unsafe impl shm::ShmPod for NodeHdr {}
    unsafe impl shm::ShmPod for Trie {}
};
// The table geometry alone cannot detect incompatible out-of-line payloads.
// Bump the seed for format changes that preserve sizes and alignments.
pub(crate) const MAGIC: u64 = {
    use core::alloc::Layout as L;
    let mut rest: &[L] = &[
        L::new::<Header>(),
        L::new::<Handler>(),
        L::new::<Slab>(),
        L::new::<MapPlan>(),
        L::new::<super::hash::Map>(),
        L::new::<Trie>(),
        L::new::<super::ring::Claims>(),
        L::new::<PerfData>(),
        L::new::<AsyncRing>(),
        L::new::<AsyncSlot>(),
    ];
    let mut tag = 0x42504654494d4508_u64;
    while let [lay, tail @ ..] = rest {
        tag = (tag ^ lay.size() as u64).wrapping_mul(0x100000001b3);
        tag = (tag ^ lay.align() as u64).wrapping_mul(0x100000001b3);
        rest = tail;
    }
    tag
};
// The status words and Handler entries follow the fixed header.
record! { Header {
    magic: AtomicU64, size: AtomicUsize, first: AtomicUsize, lock: ShmLock, epoch: AtomicU64,
    config: UnsafeCell<RuntimeConfig>, log: LogRing,
    clients: Pids, servers: Pids, cpus: AtomicU32, managed: AtomicBool,
    page: AtomicUsize, vcpu: [ShmLock;1024], names: [Spill;32], count: AtomicUsize, ring: AtomicUsize,
} }
record! { Spill { state: AtomicU32, name: UnsafeCell<[core::ffi::c_char;2048]> } }
pub(crate) fn layout(count: usize) -> usize {
    size_of::<Header>() + count * (size_of::<AtomicU64>() + size_of::<Handler>())
}
impl Header {
    #[allow(unsafe_code)]
    pub fn config(&self) -> &RuntimeConfig {
        // Only the creator writes config, before release-publishing magic.
        unsafe { &*self.config.get() }
    }
    pub fn vcpus(&self) -> &[ShmLock] {
        self.vcpu
            .get(..self.cpus.load(Relaxed) as usize)
            .unwrap_or_default()
    }
}
#[cfg(test)]
pub fn allocate(bytes: usize, align: usize) -> Option<*mut u8> {
    let seg = mapped()?;
    Some(seg.offset(seg.allocate(bytes, align)?))
}
pub fn deallocate(ptr: *mut u8) {
    let Some(hdr) = mapped() else { return };
    let off = ptr.addr().wrapping_sub(hdr.offset(0).addr());
    return_if!(off < hdr.arena.start + 16 || off >= hdr.arena.end);
    let _guard = some_or_return!(hdr.lock.acquire_with_retries(MAX_TRYLOCK_ATTEMPTS).ok());
    let owner = some_or_return!(hdr.word(off - 8)).load(Relaxed) as usize;
    let word = some_or_return!(hdr.word(owner));
    word.store(word.load(Acquire) & !1, Release);
}
#[test]
fn slab_rejects_corrupt_lock_count_without_overflow() {
    let base = size_of::<Slab>().next_multiple_of(8);
    let mut slab = Slab {
        offset: base,
        ..Default::default()
    };
    assert!(slab.valid(base).is_some() && slab.valid(base - 1).is_none());
    for locks in [super::hash::STRIPES + 1, usize::MAX] {
        slab.locks = locks;
        assert!(slab.valid(usize::MAX).is_none());
    }
    slab.locks = 1;
    assert!(slab.valid(base + size_of::<ShmLock>()).is_none());
    (slab.offset, slab.plan.bytes) = ((base + size_of::<ShmLock>()).next_multiple_of(8), 16);
    assert!(slab.valid(slab.offset + 15).is_none() && slab.valid(slab.offset + 16).is_some());
    slab.offset += 1;
    assert!(slab.valid(slab.offset + 16).is_none());
}
