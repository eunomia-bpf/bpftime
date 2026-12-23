// SPDX-License-Identifier: MIT
//! Segment-relative addresses only. Publish magic after every fixed field is ready.
use super::lock::ShmLock;
pub(crate) use crate::sys::shm::{base, close_session, header, table, with_mapped};
pub use crate::sys::shm::{created, state_mapping};
use crate::sys::{align_up, View, EINVAL, ENOMEM};
use crate::{AsyncRing, AsyncSlot, Handler, LogRing, MapPlan, PerfData, RuntimeConfig, Slab};
use core::ptr;
use core::sync::atomic::{Ordering::*, *};
// The table geometry alone cannot detect incompatible out-of-line payloads.
// Bump the seed for format changes that preserve sizes and alignments.
pub(crate) const MAGIC: u64 = {
    use core::alloc::Layout;
    let layouts = [
        Layout::new::<Header>(),
        Layout::new::<Handler>(),
        Layout::new::<Slab>(),
        Layout::new::<MapPlan>(),
        Layout::new::<crate::map::hash::Map>(),
        Layout::new::<crate::map::lpm_trie::Header>(),
        Layout::new::<crate::map::ringbuf::Claims>(),
        Layout::new::<PerfData>(),
        Layout::new::<AsyncRing>(),
        Layout::new::<AsyncSlot>(),
    ];
    let mut tag = 0x42504654494d4506_u64;
    let mut i = 0;
    while i < layouts.len() {
        tag = (tag ^ layouts[i].size() as u64).wrapping_mul(0x100000001b3);
        tag = (tag ^ layouts[i].align() as u64).wrapping_mul(0x100000001b3);
        i += 1;
    }
    tag
};
#[repr(C)]
pub(crate) struct Header {
    pub magic: AtomicU64,
    pub size: usize,
    pub first: usize,
    pub lock: ShmLock,
    pub epoch: AtomicU64,
    pub config: RuntimeConfig,
    pub log: LogRing,
    pub clients: [AtomicI32; 1024],
    pub servers: [AtomicI32; 1024],
    pub cpus: u32,
    // In the padding before page. Only a server creating the segment opts in.
    pub managed: AtomicBool,
    pub page: usize,
    pub vcpu: [ShmLock; 1024],
    pub names: [Spill; 32],
    pub count: usize,
    pub ring: usize,
    // Followed by count status words and count Handler entries.
}
#[repr(C)]
pub struct Spill {
    pub state: AtomicU32,
    pub name: core::cell::UnsafeCell<[u8; 2048]>,
}
pub fn slot(fd: i32) -> *mut Handler {
    with_mapped(ptr::null_mut(), |h| h.slot(fd))
}
pub fn bounds(addr: u64, n: u64) -> bool {
    let (p, len) = some_or_return!(state_mapping(), false);
    let off = addr.wrapping_sub(p as u64);
    off <= len as u64 && n <= len as u64 - off
}
pub(crate) fn layout(n: usize) -> usize {
    size_of::<Header>() + n * (size_of::<AtomicU64>() + size_of::<Handler>())
}
impl Header {
    pub fn valid(&self, len: usize, page: usize) -> bool {
        self.size == len
            && self.page == page
            && self.count <= 1048576
            && self.count & 1 == 0
            && layout(self.count) == self.first
            && self.first + 8 <= len
            && self.cpus <= 1024
    }
    pub fn vcpus(&self) -> &[ShmLock] {
        self.vcpu.get(..self.cpus as usize).unwrap_or_default()
    }
}
pub fn allocate(bytes: usize, align: usize) -> Option<*mut u8> {
    with_mapped(None, |h| h.allocate(bytes, align))
}
impl View<'_, Header> {
    pub fn slot(&self, fd: i32) -> *mut Handler {
        // The caller has already checked the descriptor in the status table.
        let start = size_of::<Header>() + core::mem::size_of_val(self.table());
        self.offset(start)
            .cast::<Handler>()
            .wrapping_add(fd as usize)
    }
    // Each span includes its length word. Merge free neighbours before splitting.
    // Publish the tail before setting the busy bit so owner death leaves a chain.
    pub fn reserve(&self, bytes: usize, align: usize) -> Option<usize> {
        let size = self.size;
        return_if!(bytes == 0 || bytes > size, None);
        return_if!(!align.is_power_of_two() || align > size, None);
        let at = self.words();
        let mut i = self.first;
        while let Some(word) = at(i) {
            let mut span = word.load(Acquire) as usize;
            if span & 7 == 1 && span > 1 {
                i = i.checked_add(span - 1)?;
                continue;
            }
            return_if!(span < 8 || span & 7 != 0 || span > size - i, None);
            while let Some(next) = at(i + span) {
                let next = next.load(Acquire) as usize;
                if next & 7 != 0 || next < 8 || next > size - i - span {
                    break;
                }
                span += next;
            }
            word.store(span as u64, Release);
            let off = align_up(i + 16, align)?;
            if off <= i + span && bytes <= i + span - off {
                let used = align_up(off + bytes - i, 8)?;
                if used < span {
                    at(i + used)?.store((span - used) as u64, Release);
                }
                word.store((used | 1) as u64, Release);
                at(off - 8)?.store(i as u64, Relaxed);
                return Some(off);
            }
            i += span;
        }
        None
    }
}
pub fn deallocate(p: *mut u8) {
    with_mapped((), |h| {
        let Ok(_guard) = h.lock.acquire_with_retries(255) else {
            return;
        };
        let off = p.addr().wrapping_sub(h.offset(0).addr());
        return_if!(off < h.first + 16 || off >= h.size);
        let at = h.words();
        let Some(back) = at(off - 8) else { return };
        if let Some(word) = at(back.load(Relaxed) as usize) {
            word.store(word.load(Acquire) & !1, Release);
        }
    })
}
// Publish the relative offset only after both perf metadata words are initialized.
pub fn perf_mapping(page: usize, bytes: usize) -> Result<usize, i64> {
    let capacity = bytes.saturating_sub(page);
    return_if!(bytes > isize::MAX as usize, Err(-EINVAL));
    return_if!(!capacity.is_power_of_two(), Err(-EINVAL));
    with_mapped(Err(-ENOMEM), |h| {
        let p = h.allocate(bytes, page).ok_or(-ENOMEM)?;
        let off = p.addr() - h.offset(0).addr();
        let at = h.words();
        for (i, v) in [(1040, page), (1048, capacity)] {
            at(off + i).ok_or(-EINVAL)?.store(v as u64, Relaxed);
        }
        Ok(off)
    })
}
// Prefer vacant slots. Only a locked slot marked executing by a dead
// collector may be reclaimed on the second pass. Queued work stays live.
pub fn claim(hint: &core::cell::Cell<u32>) -> Option<(i32, i32)> {
    crate::sys::shm::with_ring(None, |s| {
        if hint.get() == 0 {
            hint.set(s.prod_seed.fetch_add(1, Relaxed).wrapping_add(1));
        }
        let start = hint.replace(hint.get().wrapping_add(1));
        for reclaim in [false, true] {
            for i in 0..s.capacity {
                let idx = start.wrapping_add(i) & s.mask;
                let (lock, ready, executing) = s.flags(idx)?;
                let abandoned = || reclaim && executing.load(Relaxed) != 0;
                if ready.load(Acquire) != 0 && !abandoned() {
                    continue;
                }
                let Some(guard) = lock.take() else { continue };
                if ready.load(Acquire) != 0 {
                    if !abandoned() {
                        continue;
                    }
                    executing.store(0, Relaxed);
                    ready.store(0, Release);
                    s.dead_skipped.fetch_add(1, Relaxed);
                }
                core::mem::forget(guard);
                return Some((idx as i32, s.real_ncpu.wrapping_add(idx) as i32));
            }
        }
        None
    })
}
