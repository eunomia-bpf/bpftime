//! Lock-free stack traces over caller-owned storage with aligned frame slices.
use crate::{map::dispatch::STACK_TRACE, sys::*, Slab};
use core::{
    ptr::null_mut,
    sync::atomic::{AtomicU64, Ordering::*},
};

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
#[allow(unsafe_code)]
fn row<'a>(m: &'a StackTraceMap<'a>, key: u32) -> Option<(&'a AtomicU64, &'a [AtomicU64])> {
    return_if!(m.plan.ty != STACK_TRACE || key >= m.plan.entries, None);
    let stride = 1 + m.plan.size as usize / 8;
    let off = m.offset + key as usize * stride * 8;
    // Each aligned row includes its own state word.
    unsafe { m.slice(off, stride) }?.split_first()
}
fn combine(seed: u64, value: u64) -> u64 {
    let v = value.wrapping_add(0x9e3779b97f4a7c15);
    seed ^ v.wrapping_add(seed << 6).wrapping_add(seed >> 2)
}
pub(crate) fn hash_frames(frames: &[u64]) -> u64 {
    let seed = combine(0, frames.len() as u64);
    frames.iter().copied().fold(seed, combine)
}
pub(crate) fn fill(m: &StackTraceMap, frames: &[u64], flags: u64) -> i64 {
    let id = hash_frames(frames)
        .checked_rem(m.plan.entries.into())
        .unwrap_or(0) as u32;
    let (state, slot) = some_or_return!(row(m, id), -EINVAL);
    let n = frames.len().min(slot.len());
    let old = state.load(Acquire);
    return_if!(old == WRITING, -EBUSY);
    if old != 0 {
        let equal = || slot.iter().zip(frames).all(|(v, &f)| v.load(Acquire) == f);
        return_if!(
            flags & 512 != 0 || old == n as u64 + 1 && equal(),
            id.into()
        );
        return_if!(flags & 1024 == 0, -EEXIST);
    }
    return_if!(!claim(state, old), -EBUSY);
    for (i, v) in slot.iter().enumerate() {
        v.store(frames.get(i).copied().unwrap_or(0), Relaxed);
    }
    state.store(n as u64 + 1, Release);
    id as i64
}
pub(crate) fn lookup(m: &StackTraceMap, key: u32) -> *mut u64 {
    let (state, slot) = some_or_return!(row(m, key), null_mut());
    return_if!(matches!(state.load(Acquire), 0 | WRITING), null_mut());
    slot.as_ptr().cast_mut().cast()
}
pub(crate) fn remove(m: &StackTraceMap, key: u32, out: Option<ShmSlice<'_>>) -> i64 {
    let (state, slot) = some_or_return!(row(m, key), -ENOENT);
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
