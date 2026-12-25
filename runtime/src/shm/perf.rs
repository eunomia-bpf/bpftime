// SPDX-License-Identifier: MIT
//! Shared perf event state and sample admission.
use super::lock::ShmLock;
use super::ring::Ring;
use crate::map::{perf, Data, Key};
use crate::sys::shm::mapped;
use crate::sys::{E2BIG, EBUSY, ECANCELED, EINVAL, ENOMEM};
use crate::INVALID;
use core::sync::atomic::{Ordering::*, *};
/// Include the raw prefix and alignment slack in the 16-bit perf header size.
pub(crate) fn record_size<T>(payload: usize) -> Option<u16> {
    u16::try_from(Ring::record_size(size_of::<T>(), payload)?).ok()
}

pub(crate) fn admit<T>(size: usize, ring: Option<T>) -> Result<T, i32> {
    record_size::<perf::PerfSampleRaw>(size).ok_or(-E2BIG as i32)?;
    ring.ok_or(0)
}
pub(crate) fn finish(idx: i32, rc: i32, release: impl FnOnce(i32)) -> i32 {
    // After installation, reset owns the spill cell and may already
    // have handed it to another event. Only undo a private reservation.
    return_if!(rc == -ECANCELED, -EBUSY as i32);
    if rc < 0 && idx >= 0 {
        release(idx);
    }
    rc
}
#[test]
fn spill_cleanup_depends_on_ownership_transfer() {
    for (status, expected, cleanup) in [
        (-ECANCELED, -EBUSY as i32, false),
        (-EBUSY as i32, -EBUSY as i32, true),
    ] {
        let mut released = false;
        let rc = finish(3, status, |idx| {
            assert_eq!(idx, 3);
            released = true;
        });
        assert_eq!((rc, released), (expected, cleanup));
    }
}

record! { PerfData {
    cpu: i32, config: i64, sample_type: i32, sample_period_or_freq: AtomicU64,
    is_freq: AtomicBool, target_pid: AtomicI32, pagesize: usize, mapping: PerfMapping,
    lost_records: AtomicU64, write_lock: ShmLock,
} }
/// # Safety
/// Keep the event and its shared segment live through the returned mapping.
#[allow(unsafe_code)]
pub unsafe fn perf_mapping(event: *mut PerfData, bytes: usize) -> Result<Data, i64> {
    unsafe { event.as_ref() }
        .ok_or(-EINVAL)?
        .ensure_mapping(bytes)
}
impl PerfData {
    fn ensure_mapping(&self, bytes: usize) -> Result<Data, i64> {
        let page = self.pagesize;
        let m = &self.mapping;
        return_if!(page < 1056, Err(-EINVAL));
        if m.len.load(Acquire) == 0 {
            let _guard = self.write_lock.acquire().map_err(|_| -EBUSY)?;
            if m.len.load(Acquire) == 0 {
                let cap = bytes.saturating_sub(page);
                return_if!(bytes > isize::MAX as usize, Err(-EINVAL));
                return_if!(!cap.is_power_of_two(), Err(-EINVAL));
                let h = mapped().ok_or(-ENOMEM)?;
                let off = h.allocate(bytes, page).ok_or(-ENOMEM)?;
                // Publish the relative offset only after both metadata words are initialized.
                for (i, v) in [(1040, page), (1048, cap)] {
                    h.word(off + i).ok_or(-EINVAL)?.store(v as u64, Relaxed);
                }
                m.offset.store(off, Relaxed);
                m.len.store(bytes, Release);
            }
        }
        let (b, len) = self.buffer().ok_or(-EINVAL)?;
        (bytes <= len).then_some(b).ok_or(-EINVAL)
    }
    // The nonzero length release-publishes the mapping and both metadata words.
    pub(crate) fn buffer(&self) -> Option<(Data, usize)> {
        let len = self.mapping.len.load(Acquire);
        let b = mapped()?.payload::<u64>(self.mapping.offset.load(Relaxed), len)?;
        Some((b.cast(), len))
    }
    #[allow(unsafe_code)]
    pub(crate) fn ring(&self) -> Option<PerfRing<'_>> {
        let page = self.pagesize;
        return_if!(page < 1056, None);
        let (b, len) = self.buffer()?;
        let capacity = len.checked_sub(page)?;
        let [head, tail] = unsafe { &*b.add(1024).cast::<[AtomicU64; 2]>() };
        Some(PerfRing {
            head,
            tail,
            base: b.wrapping_add(page),
            capacity,
        })
    }
}
record! { PerfMapping { offset: AtomicUsize, len: AtomicUsize } }
// The producer owns the write lock while appending either record type.
pub(crate) struct PerfRing<'a> {
    pub(crate) head: &'a AtomicU64,
    pub(crate) tail: &'a AtomicU64,
    pub(crate) base: Data,
    pub(crate) capacity: usize,
}
impl PerfRing<'_> {
    #[allow(unsafe_code)]
    pub(crate) unsafe fn append<T>(&self, make: impl FnOnce(u16) -> T, buf: Key, n: usize) -> i32 {
        let ring = some_or_return!(Ring::new(self.capacity), INVALID);
        return_if!(n > 0 && buf.is_null(), INVALID);
        let len = some_or_return!(record_size::<T>(n), -E2BIG as i32);
        let pos = self.head.load(Acquire);
        return_if!(len as usize > self.capacity, -crate::sys::ENOSPC as i32);
        let end = status!(ring.end(pos, self.tail.load(Acquire), len.into(), 1));
        let header = make(len);
        unsafe {
            ring.write(self.base, pos, (&raw const header).cast(), size_of::<T>());
            ring.write(self.base, pos + size_of::<T>() as u64, buf, n);
        }
        self.head.store(end, Release);
        0
    }
    #[allow(unsafe_code)]
    pub(crate) unsafe fn output(&self, lost: &AtomicU64, buf: Key, n: usize) -> i32 {
        // Contending producers can still report losses under our write lock.
        // Subtract only the losses we successfully published.
        let pending = lost.load(Acquire);
        if pending != 0 && unsafe { self.append(|l| perf::lost(l, pending), buf, 0) } == 0 {
            lost.fetch_sub(pending, AcqRel);
        }
        // Oversize is a caller error. Other failures count as dropped samples.
        let rc = unsafe { self.append(perf::sample, buf, n) };
        return_if!(rc == -E2BIG as i32, rc);
        if rc != 0 {
            lost.fetch_add(1, Relaxed);
        }
        0
    }
}
