//! Lock-free stack traces over caller-owned storage; frame inputs may be unaligned.
use crate::{
    ffi::StackTraceMap,
    sys::{atom64, EBUSY, EEXIST, EINVAL, ENOENT},
};
use core::{
    ptr,
    sync::atomic::{AtomicU64, Ordering::*},
};
const WRITING: u64 = u64::MAX;
impl StackTraceMap {
    #[forbid(unsafe_code)]
    fn slot(&self, i: u32) -> *mut u64 {
        self.slots.wrapping_add(i as usize * (self.depth + 1))
    }
}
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
pub(crate) unsafe fn fill(m: &StackTraceMap, frames: &[u64], flags: u64) -> i64 {
    return_if!(m.max_entries == 0, -EINVAL);
    let count = frames.len();
    let n = count.min(m.depth);
    let frame = |i| frames.get(i).copied().unwrap_or(0);
    let id = hash_frames(count, frame)
        .checked_rem(m.max_entries as u64)
        .unwrap_or(0) as u32;
    let slot = m.slot(id);
    let state = atom64(slot);
    let old = state.load(Acquire);
    return_if!(old == WRITING, -EBUSY);
    if old != 0 {
        let equal = || {
            state.load(Acquire) == n as u64 + 1
                && (0..n).all(|i| atom64(slot.add(i + 1)).load(Acquire) == frame(i))
        };
        return_if!(flags & 512 != 0 || equal(), id.into());
        return_if!(flags & 1024 == 0, -EEXIST);
    }
    return_if!(!claim(state, old), -EBUSY);
    for i in 0..m.depth {
        let value = frame(i);
        atom64(slot.add(i + 1)).store(value, Relaxed);
    }
    state.store(n as u64 + 1, Release);
    id as i64
}
pub(crate) unsafe fn lookup(m: &StackTraceMap, key: u32) -> *mut u64 {
    return_if!(key >= m.max_entries, ptr::null_mut());
    match atom64(m.slot(key)).load(Acquire) {
        0 | WRITING => ptr::null_mut(),
        _ => m.slot(key).add(1),
    }
}
pub(crate) unsafe fn remove(m: &StackTraceMap, key: u32, out: *mut u64) -> i64 {
    return_if!(key >= m.max_entries, -ENOENT);
    let slot = m.slot(key);
    let state = atom64(slot);
    let current = state.load(Acquire);
    return_if!(current == 0, -ENOENT);
    return_if!(!claim(state, current), -EBUSY);
    if !out.is_null() {
        for i in 0..m.depth {
            ptr::write_unaligned(out.add(i), atom64(slot.add(i + 1)).load(Acquire));
        }
    }
    state.store(0, Release);
    0
}
pub(crate) unsafe fn next_key(m: &StackTraceMap, key: *const u32, next: *mut u32) -> i64 {
    return_if!(next.is_null(), -EINVAL);
    let start = if key.is_null() {
        0
    } else {
        let k = ptr::read_unaligned(key);
        return_if!(k >= m.max_entries, -ENOENT);
        k + 1
    };
    let i = some_or_return!(
        (start..m.max_entries).find(|&i| !lookup(m, i).is_null()),
        -ENOENT
    );
    next.write_unaligned(i);
    0
}
