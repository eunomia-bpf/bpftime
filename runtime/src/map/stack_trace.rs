//! Lock-free stack traces over caller-owned storage with aligned frame slices.
use crate::StackTraceMap;
fn combine(seed: u64, value: u64) -> u64 {
    seed ^ value
        .wrapping_add(0x9e3779b97f4a7c15)
        .wrapping_add(seed << 6)
        .wrapping_add(seed >> 2)
}
pub(crate) fn hash_frames(frames: &[u64]) -> u64 {
    let seed = combine(0, frames.len() as u64);
    frames.iter().copied().fold(seed, combine)
}
pub(crate) fn fill(m: &StackTraceMap, frames: &[u64], flags: u64) -> i64 {
    let id = hash_frames(frames)
        .checked_rem(m.plan.entries.into())
        .unwrap_or(0) as u32;
    m.fill_row(id, frames, flags & 512 != 0, flags & 1024 != 0)
}
pub(crate) use crate::shm::hash::{lookup_row as lookup, remove_row as remove};
