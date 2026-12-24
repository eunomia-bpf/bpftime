//! Lock-free stack traces over caller-owned storage; frame inputs may be unaligned.
use crate::{
    sys::{EINVAL, ENOENT},
    StackTraceMap,
};
fn combine(seed: u64, value: u64) -> u64 {
    seed ^ value
        .wrapping_add(0x9e3779b97f4a7c15)
        .wrapping_add(seed << 6)
        .wrapping_add(seed >> 2)
}
pub(crate) fn hash_frames(count: usize, read: impl Fn(usize) -> u64) -> u64 {
    (0..count).fold(combine(0, count as u64), |seed, i| combine(seed, read(i)))
}
pub(crate) fn fill(m: &StackTraceMap, frames: &[u64], flags: u64) -> i64 {
    let frame = |i| frames.get(i).copied().unwrap_or(0);
    let id = hash_frames(frames.len(), frame)
        .checked_rem(m.plan.entries as u64)
        .unwrap_or(0) as u32;
    m.fill_row(id, frames, flags & 512 != 0, flags & 1024 != 0)
}
pub(crate) use crate::shm::hash::{lookup_row as lookup, remove_row as remove};
#[allow(unsafe_code)]
pub(crate) unsafe fn next_key(m: &StackTraceMap, key: *const u32, next: *mut u32) -> i64 {
    return_if!(next.is_null(), -EINVAL);
    let k = unsafe { crate::sys::read_key(key.cast()) };
    return_if!(!key.is_null() && k >= m.plan.entries, -ENOENT);
    let start = k.wrapping_add(1); // A null key starts at zero.
    let found = (start..m.plan.entries).find(|&i| !lookup(m, i).is_null());
    unsafe { next.write_unaligned(some_or_return!(found, -ENOENT)) };
    0
}
