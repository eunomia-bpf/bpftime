/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Software perf ring over caller-owned preallocated shared memory,
//! shared perf event state, and sample admission.
use super::handler_manager::{get, Handler};
use super::{lock::ShmLock, ring::Ring, segment::mapped};
use crate::map::{Data, Key};
use crate::sys::{ShmSlice, E2BIG, EBUSY, ECANCELED, EINVAL, ENOMEM, ENOTSUP};
use crate::INVALID;
use core::ptr::from_ref;
use core::sync::atomic::{Ordering::*, *};

// software perf records (linux/perf_event.h): 2=PERF_RECORD_LOST, 9=PERF_RECORD_SAMPLE
pub(crate) const PERF_RECORD_SAMPLE: u32 = 9;
#[repr(C)]
pub(crate) struct PerfSampleRaw(u32, u16, u16, u32);
#[cfg(test)]
#[repr(C)]
pub(crate) struct Lost(u32, u16, u16, u64, u64, u64);
fn encode_hdr<const N: usize>(kind: u32, size: u16, off: usize, extra: &[u8]) -> [u8; N] {
    let mut out = [0u8; N];
    out[0..4].copy_from_slice(&kind.to_ne_bytes());
    out[6..8].copy_from_slice(&size.to_ne_bytes());
    out[off..off + extra.len()].copy_from_slice(extra);
    out
}
pub(crate) fn sample_bytes(size: u16) -> [u8; size_of::<PerfSampleRaw>()] {
    let payload = u32::from(size).saturating_sub(size_of::<PerfSampleRaw>() as u32);
    encode_hdr(PERF_RECORD_SAMPLE, size, 8, &payload.to_ne_bytes())
}
/// Include the raw prefix and alignment slack in the 16-bit perf header size.
pub(crate) fn record_size<T>(payload: usize) -> Option<u16> {
    u16::try_from(Ring::record_size(size_of::<T>(), payload)?).ok()
}
pub(crate) fn admit<T>(size: usize, ring: Option<T>) -> Result<T, i32> {
    record_size::<PerfSampleRaw>(size).ok_or(-E2BIG as i32)?;
    ring.ok_or(0)
}
pub(crate) fn finish_event(idx: i32, rc: i32, release: impl FnOnce(i32)) -> i32 {
    // After installation, reset owns the spill cell and may already
    // have handed it to another event. Only undo a private reservation.
    return_if!(rc == -ECANCELED, -EBUSY as i32);
    (rc < 0 && idx >= 0).then(|| release(idx));
    rc
}
#[test]
fn spill_cleanup_depends_on_ownership_transfer() {
    assert_eq!((size_of::<PerfSampleRaw>(), size_of::<Lost>()), (12, 32));
    for (status, expected, cleanup) in [
        (-ECANCELED, -EBUSY as i32, false),
        (-EBUSY as i32, -EBUSY as i32, true),
    ] {
        let mut hit = None;
        assert_eq!(finish_event(3, status, |idx| hit = Some(idx)), expected);
        assert_eq!(hit, cleanup.then_some(3));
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
    let ev = unsafe { event.as_ref() }.ok_or(-EINVAL)?;
    ev.ensure_mapping(bytes)
}
impl PerfData {
    fn ensure_mapping(&self, bytes: usize) -> Result<Data, i64> {
        let (page, map) = (self.pagesize, &self.mapping);
        return_if!(page < 1056, Err(-EINVAL));
        if map.len.load(Acquire) == 0 {
            let _guard = self.write_lock.acquire().map_err(|_| -EBUSY)?;
            if map.len.load(Acquire) == 0 {
                let cap = bytes.saturating_sub(page);
                let bad = bytes > isize::MAX as usize || !cap.is_power_of_two();
                return_if!(bad, Err(-EINVAL));
                let seg = mapped().ok_or(-ENOMEM)?;
                let off = seg.allocate(bytes, page).ok_or(-ENOMEM)?;
                // Publish the relative offset only after both metadata words are initialized.
                let (data_off, data_size) = (seg.word(off + 1040), seg.word(off + 1048));
                data_off.ok_or(-EINVAL)?.store(page as u64, Relaxed);
                data_size.ok_or(-EINVAL)?.store(cap as u64, Relaxed);
                map.offset.store(off, Relaxed);
                map.len.store(bytes, Release);
            }
        }
        let (buf, len) = self.buffer().ok_or(-EINVAL)?;
        (bytes <= len).then_some(buf).ok_or(-EINVAL)
    }
    // The nonzero length release-publishes the mapping and both metadata words.
    pub(crate) fn buffer(&self) -> Option<(Data, usize)> {
        let len = self.mapping.len.load(Acquire);
        let off = self.mapping.offset.load(Relaxed);
        Some((mapped()?.payload::<u64>(off, len)?.as_ptr().cast(), len))
    }
    pub(crate) fn ring(&self) -> Option<PerfRing<'_>> {
        let page = self.pagesize;
        return_if!(page < 1056, None);
        let (hdr, len) = (mapped()?, self.mapping.len.load(Acquire));
        let (off, capacity) = (self.mapping.offset.load(Relaxed), len.checked_sub(page)?);
        let base = hdr.arena_slice(off.checked_add(page)?, capacity)?;
        let (head, tail) = (hdr.word(off + 1024)?, hdr.word(off + 1032)?);
        Some(PerfRing {
            head,
            tail,
            base,
            capacity,
        })
    }
}
record! { PerfMapping { offset: AtomicUsize, len: AtomicUsize } }
// The producer owns the write lock while appending either record type.
pub(crate) struct PerfRing<'a> {
    pub(crate) head: &'a AtomicU64,
    pub(crate) tail: &'a AtomicU64,
    pub(crate) base: ShmSlice<'a>,
    pub(crate) capacity: usize,
}
impl PerfRing<'_> {
    pub(crate) fn append<const N: usize>(
        &self,
        hdr: impl FnOnce(u16) -> [u8; N],
        raw: &[u8],
    ) -> i32 {
        let ring = some_or_return!(Ring::new(self.capacity), INVALID);
        let total = some_or_return!(record_size::<[u8; N]>(raw.len()), -E2BIG as i32);
        let pos = self.head.load(Acquire);
        let end = status!(ring.end(pos, self.tail.load(Acquire), total.into(), 1));
        ring.write(self.base, pos, &hdr(total));
        ring.write(self.base, pos + N as u64, raw);
        self.head.store(end, Release);
        0
    }
    pub(crate) fn output(&self, lost: &AtomicU64, payload: &[u8]) -> i32 {
        // Contending producers can still report losses under our write lock.
        // Subtract only the losses we successfully published.
        let pending = lost.load(Acquire);
        let lost_rec = |len| encode_hdr::<32>(2, len, 16, &pending.to_ne_bytes());
        (pending != 0 && self.append(lost_rec, &[]) == 0).then(|| lost.fetch_sub(pending, AcqRel));
        // Oversize is a caller error. Other failures count as dropped samples.
        let rc = self.append(sample_bytes, payload);
        return_if!(rc == 0 || rc == -E2BIG as i32, rc);
        lost.fetch_add(1, Relaxed);
        0
    }
}
pub fn bpftime_perf_data(fd: i32) -> *mut PerfData {
    let ev = get(fd, 4).and_then(Handler::perf);
    ev.map_or(Default::default(), |ptr| from_ref(ptr).cast_mut())
}
pub(crate) fn perf_set_enabled(enabled: Option<&AtomicBool>, value: bool) -> i32 {
    some_or_return!(enabled, INVALID).store(value, Release);
    0
}
pub fn configure_perf(fd: i32, period: u64, freq: bool, pid: i32, on: bool) -> i32 {
    let ent = some_or_return!(get(fd, 4), INVALID);
    let perf = some_or_return!(ent.perf(), INVALID);
    perf.sample_period_or_freq.store(period, Relaxed);
    perf.is_freq.store(freq, Relaxed);
    perf.target_pid.store(pid, Relaxed);
    perf_set_enabled(Some(&ent.enabled), on)
}
// Safe core for software perf event output after FFI validates the payload slice.
fn perf_output(fd: i32, payload: &[u8]) -> i32 {
    let ent = some_or_return!(get(fd, 4), INVALID);
    let perf = some_or_return!(ent.perf(), -ENOTSUP as i32);
    let ring = status!(admit(payload.len(), perf.ring()));
    let Ok(_guard) = perf.write_lock.acquire_with_retries(128) else {
        perf.lost_records.fetch_add(1, Relaxed);
        return -EBUSY as i32;
    };
    ring.output(&perf.lost_records, payload)
}
#[allow(unsafe_code)]
pub unsafe fn bpftime_perf_event_output(fd: i32, buf: Key, len: usize) -> i32 {
    return_if!(len > 0 && buf.is_null(), INVALID);
    let data = (len != 0).then(|| unsafe { core::slice::from_raw_parts(buf, len) });
    perf_output(fd, data.unwrap_or(&[]))
}
