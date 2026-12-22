//! Lock-free stack traces over caller-owned storage; frame inputs may be unaligned.
use crate::{
    ffi::StackTraceMap,
    sys::{EBUSY, EEXIST, EINVAL, ENOENT},
};
use core::{
    mem::MaybeUninit,
    ptr,
    sync::atomic::{AtomicU64, Ordering::*},
};
const WRITING: u64 = u64::MAX;
#[forbid(unsafe_code)]
fn claim(state: &AtomicU64, current: u64) -> bool {
    current != WRITING
        && state
            .compare_exchange(current, WRITING, AcqRel, Acquire)
            .is_ok()
}
#[forbid(unsafe_code)]
fn combine(seed: u64, value: u64) -> u64 {
    seed ^ value
        .wrapping_add(0x9e3779b97f4a7c15)
        .wrapping_add(seed << 6)
        .wrapping_add(seed >> 2)
}
#[forbid(unsafe_code)]
pub(crate) fn hash_frames(count: usize, read: impl Fn(usize) -> u64) -> u64 {
    (0..count).fold(combine(0, count as u64), |seed, i| combine(seed, read(i)))
}
#[forbid(unsafe_code)]
pub(crate) fn fill(m: &StackTraceMap, frames: &[u64], flags: u64) -> i64 {
    let frame = |i| frames.get(i).copied().unwrap_or(0);
    let id = hash_frames(frames.len(), frame)
        .checked_rem(m.entries() as u64)
        .unwrap_or(0) as u32;
    let (state, slot) = some_or_return!(m.slot(id), -EINVAL);
    let n = frames.len().min(slot.len());
    let old = state.load(Acquire);
    return_if!(old == WRITING, -EBUSY);
    if old != 0 {
        let equal = || {
            state.load(Acquire) == n as u64 + 1
                && slot.iter().zip(frames).all(|(v, &f)| v.load(Acquire) == f)
        };
        return_if!(flags & 512 != 0 || equal(), id.into());
        return_if!(flags & 1024 == 0, -EEXIST);
    }
    return_if!(!claim(state, old), -EBUSY);
    for (i, v) in slot.iter().enumerate() {
        v.store(frame(i), Relaxed);
    }
    state.store(n as u64 + 1, Release);
    id as i64
}
#[forbid(unsafe_code)]
pub(crate) fn lookup(m: &StackTraceMap, key: u32) -> *mut u64 {
    let (state, slot) = some_or_return!(m.slot(key), ptr::null_mut());
    match state.load(Acquire) {
        0 | WRITING => ptr::null_mut(),
        _ => slot.as_ptr().cast_mut().cast(),
    }
}
pub(crate) unsafe fn remove(m: &StackTraceMap, key: u32, out: *mut u64) -> i64 {
    let (state, slot) = some_or_return!(m.slot(key), -ENOENT);
    let current = state.load(Acquire);
    return_if!(current == 0, -ENOENT);
    return_if!(!claim(state, current), -EBUSY);
    if !out.is_null() {
        // The caller's output may be unaligned and initially uninitialized.
        let dst = core::slice::from_raw_parts_mut(out.cast::<MaybeUninit<[u8; 8]>>(), slot.len());
        for (d, v) in dst.iter_mut().zip(slot) {
            d.write(v.load(Acquire).to_ne_bytes());
        }
    }
    state.store(0, Release);
    0
}
pub(crate) unsafe fn next_key(m: &StackTraceMap, key: *const u32, next: *mut u32) -> i64 {
    return_if!(next.is_null(), -EINVAL);
    let k = crate::sys::read_key(key.cast());
    return_if!(!key.is_null() && k >= m.entries(), -ENOENT);
    let start = k.wrapping_add(1); // A null key starts at zero.
    let found = (start..m.entries()).find(|&i| !lookup(m, i).is_null());
    next.write_unaligned(some_or_return!(found, -ENOENT));
    0
}
