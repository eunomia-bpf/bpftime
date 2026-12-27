// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::table::{get, Handler};
use crate::map::{
    ringbuf::{BUSY, DISCARD, HEADER},
    Data,
};
pub use crate::shm::ring::RingView;
pub(crate) use crate::shm::ring::RingbufFetchCb;
use crate::{map::Key, ring_view, sys, LogRecord, LogRing, Ptr, INVALID};
use core::sync::atomic::{Ordering::*, *};
pub unsafe fn ring_reserve(fd: i32, size: u64) -> Result<Data, i64> {
    ring_view(fd).reserve(fd, size as usize)
}
pub unsafe fn bpftime_ringbuf_submit(fd: i32, sample: Data, discard: i32) {
    let RingView { data, cap, .. } = ring_view(fd);
    let off = sample.addr().saturating_sub(data.addr());
    return_if!(!sample.cast::<u32>().is_aligned() || !(HEADER..=cap as usize).contains(&off));
    unsafe { publish_record(data.add(off - HEADER).cast(), discard) }
}
pub(crate) unsafe fn publish_record(header: *mut u32, discard: i32) {
    let h = unsafe { AtomicU32::from_ptr(header) };
    let len = h.load(Acquire) & !BUSY;
    h.store(len | if discard != 0 { DISCARD } else { 0 }, Release);
}
/// Drain committed records, invoking `cb` per payload. Stop at a BUSY header
/// or negative callback and return the count or that negative error.
pub(crate) unsafe fn poll_ringbuf(fd: i32, ctx: Ptr, cb: Option<RingbufFetchCb>) -> i32 {
    return_if!(cb.is_none(), INVALID);
    ring_view(fd).consume(ctx, cb)
}
pub fn bpftime_ready(fd: i32) -> bool {
    match unsafe { bpftime_perf_data(fd).as_ref() }.and_then(PerfData::ring) {
        Some(r) => r.head.load(Acquire) != r.tail.load(Acquire),
        None => ring_view(fd).consume(core::ptr::null_mut(), None) > 0,
    }
}

pub use crate::shm::perf::{perf_mapping, PerfData, PerfMapping};
pub fn bpftime_perf_data(fd: i32) -> *mut PerfData {
    get(fd, 4).and_then(Handler::perf).unwrap_or_default()
}
pub(crate) fn perf_set_enabled(enabled: Option<&AtomicBool>, value: bool) -> i32 {
    enabled.map_or(INVALID, |flag| (flag.store(value, Release), 0).1)
}
pub fn configure_perf(fd: i32, period: u64, freq: bool, pid: i32, on: bool) -> i32 {
    let h = some_or_return!(get(fd, 4), INVALID);
    let p = some_or_return!(h.perf().and_then(|p| unsafe { p.as_ref() }), INVALID);
    p.sample_period_or_freq.store(period, Relaxed);
    p.is_freq.store(freq, Relaxed);
    p.target_pid.store(pid, Relaxed);
    perf_set_enabled(Some(&h.enabled), on)
}
pub unsafe fn bpftime_perf_event_output(fd: i32, buf: Key, n: usize) -> i32 {
    let h = some_or_return!(get(fd, 4), INVALID);
    let p = unsafe { &*some_or_return!(h.perf(), -sys::ENOTSUP as i32) };
    let ring = status!(crate::shm::perf::admit(n, p.ring()));
    let Ok(_guard) = p.write_lock.acquire_with_retries(128) else {
        p.lost_records.fetch_add(1, Relaxed);
        return -sys::EBUSY as i32;
    };
    unsafe { ring.output(&p.lost_records, buf, n) }
}
pub(crate) static LOG_RING: AtomicPtr<LogRing> = AtomicPtr::new(core::ptr::null_mut());
// Pair unbind and the reader/writer check with active ring access in one total order.
static DRAINS: AtomicU64 = AtomicU64::new(0);
pub(crate) fn bind_log_ring(ring: *mut LogRing) -> bool {
    bpftime_vm::set_error_log(|msg| with_log_ring(|r| _ = r.push(4, msg)));
    LOG_RING.store(ring, Ordering::SeqCst);
    DRAINS.load(Ordering::SeqCst) == 0
}
pub(crate) fn with_log_ring<R: Default>(f: impl FnOnce(&LogRing) -> R) -> R {
    DRAINS.fetch_add(1, Ordering::SeqCst);
    // Unbinding clears the pointer and waits for DRAINS == 0 before unmapping.
    let out = unsafe { LOG_RING.load(Ordering::SeqCst).as_ref() }.map_or_else(R::default, f);
    DRAINS.fetch_sub(1, Ordering::SeqCst);
    out
}
/// # Safety
/// Kept `unsafe` for caller compatibility while synchronizing through `DRAINS`.
pub unsafe fn log_emit(level: i32, data: &[u8]) {
    with_log_ring(|ring| _ = ring.push(level, data));
}
pub fn drain_logs(out: &mut [LogRecord]) -> usize {
    return_if!(out.is_empty(), 0);
    with_log_ring(|ring| ring.drain(out))
}
