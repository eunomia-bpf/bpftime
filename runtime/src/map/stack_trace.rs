//! Lock-free stack traces over caller-owned storage; frame inputs may be unaligned.
use crate::{
    ffi::StackTraceMap,
    sys::{atom64, EBUSY, EEXIST, EINVAL, ENOENT},
};
use core::{ptr, sync::atomic::Ordering::*};
const WRITING: u64 = u64::MAX;
#[forbid(unsafe_code)]
pub(crate) fn valid(h: Option<&StackTraceMap>) -> Option<&StackTraceMap> {
    h.filter(|m| !m.slots.is_null())
}

impl StackTraceMap {
    #[forbid(unsafe_code)]
    fn slot(&self, i: u32) -> *mut u64 {
        self.slots.wrapping_add(i as usize * self.stride as usize)
    }
    unsafe fn equal(&self, i: u32, n: u32, frames: *const u64, by_hash: bool) -> bool {
        if by_hash {
            return true;
        }
        let slot = self.slot(i);
        atom64(slot).load(Acquire) == n as u64 + 1
            && (0..n as usize).all(|j| {
                atom64(slot.add(j + 1)).load(Acquire) == ptr::read_unaligned(frames.add(j))
            })
    }
}
#[forbid(unsafe_code)]
pub(crate) fn layout(n: u32, depth: u32) -> Option<(u32, u32, usize)> {
    if n == 0 {
        return None;
    }
    let pool = n;
    let stride = depth.checked_add(1)?;
    Some((
        pool,
        stride,
        (pool as usize)
            .checked_mul(stride as usize)?
            .checked_mul(8)?,
    ))
}
#[forbid(unsafe_code)]
pub(crate) fn trace_plan(key: u32, size: u32, n: u32) -> StackTraceMap {
    match layout(n, size / 8) {
        Some((pool_size, stride, _)) if key == 4 && size.is_multiple_of(8) => StackTraceMap {
            max_entries: n,
            max_stack_entries: size / 8,
            pool_size,
            stride,
            ..Default::default()
        },
        _ => StackTraceMap::default(),
    }
}
#[forbid(unsafe_code)]
fn combine(seed: u64, value: u64) -> u64 {
    seed ^ value
        .wrapping_add(0x9e3779b97f4a7c15)
        .wrapping_add(seed << 6)
        .wrapping_add(seed >> 2)
}
#[forbid(unsafe_code)]
pub(crate) fn hash_frames(count: usize, missing: bool, read: impl Fn(usize) -> u64) -> u64 {
    if missing && count != 0 {
        return 0;
    }
    (0..count).fold(combine(0, count as u64), |seed, i| combine(seed, read(i)))
}
pub(crate) unsafe fn fill(
    m: &StackTraceMap,
    frames: *const u64,
    count: usize,
    (reuse, fast): (u8, u8),
) -> i64 {
    if m.max_entries == 0 || (frames.is_null() && count != 0) {
        return -EINVAL;
    }
    let n = count.min(m.max_stack_entries as usize) as u32;
    let id = hash_frames(count, false, |i| frames.add(i).read_unaligned())
        .checked_rem(m.max_entries as u64)
        .unwrap_or(0) as u32;
    let slot = m.slot(id);
    let state = atom64(slot);
    let old = state.load(Acquire);
    if old == WRITING {
        return -EBUSY;
    }
    if old != 0 {
        if m.equal(id, n, frames, fast != 0) {
            return id.into();
        }
        if reuse == 0 {
            return -EEXIST;
        }
    }
    if state
        .compare_exchange(old, WRITING, AcqRel, Acquire)
        .is_err()
    {
        return -EBUSY;
    }
    for i in 0..m.max_stack_entries as usize {
        let value = if i < n as usize {
            ptr::read_unaligned(frames.add(i))
        } else {
            0
        };
        atom64(slot.add(i + 1)).store(value, Relaxed);
    }
    state.store(n as u64 + 1, Release);
    id as i64
}
pub(crate) unsafe fn lookup(m: &StackTraceMap, key: u32) -> *mut u64 {
    if key >= m.max_entries {
        return ptr::null_mut();
    }
    match atom64(m.slot(key)).load(Acquire) {
        0 | WRITING => ptr::null_mut(),
        _ => m.slot(key).add(1),
    }
}
pub(crate) unsafe fn remove(m: &StackTraceMap, key: u32, out: *mut u64) -> i64 {
    if key >= m.max_entries {
        return -ENOENT;
    }
    let state = atom64(m.slot(key));
    let current = state.load(Acquire);
    if current == 0 {
        return -ENOENT;
    }
    if current == WRITING
        || state
            .compare_exchange(current, WRITING, AcqRel, Acquire)
            .is_err()
    {
        return -EBUSY;
    }
    if !out.is_null() {
        for i in 0..m.max_stack_entries as usize {
            ptr::write_unaligned(out.add(i), atom64(m.slot(key).add(i + 1)).load(Acquire));
        }
    }
    state.store(0, Release);
    0
}
pub(crate) unsafe fn next_key(h: *mut StackTraceMap, key: *const u32, next: *mut u32) -> i64 {
    let Some(m) = valid(h.as_ref()) else {
        return -EINVAL;
    };
    if next.is_null() {
        return -EINVAL;
    }
    let start = if key.is_null() {
        0
    } else {
        let k = ptr::read_unaligned(key);
        if k >= m.max_entries {
            return -ENOENT;
        }
        k + 1
    };
    for i in start..m.max_entries {
        if !lookup(m, i).is_null() {
            ptr::write_unaligned(next, i);
            return 0;
        }
    }
    -ENOENT
}
