//! Lock-free stack traces over caller-owned storage; frame inputs may be unaligned.
use crate::{
    ffi::StackTraceMap,
    sys::{atom64, E2BIG, EEXIST, EINVAL, ENOENT},
};
use core::{
    ptr,
    sync::atomic::{AtomicU64, Ordering::*},
};
const EMPTY: u32 = u32::MAX;
#[forbid(unsafe_code)]
pub(crate) fn valid(h: Option<&StackTraceMap>) -> Option<&StackTraceMap> {
    h.filter(|m| !m.buckets.is_null() && !m.slots.is_null() && !m.free_head.is_null())
}

impl StackTraceMap {
    #[forbid(unsafe_code)]
    fn slot(&self, i: u32) -> *mut u64 {
        self.slots.wrapping_add(i as usize * self.stride as usize)
    }
    unsafe fn bucket(&self, i: u32) -> &AtomicU64 {
        atom64(self.buckets.add(i as usize))
    }
    // An ABA tag protects free-list publication; slots are never unmapped.
    unsafe fn transfer(&self, returned: Option<u32>) -> u32 {
        let head = atom64(self.free_head);
        let mut old = head.load(Acquire);
        loop {
            let index = old as u32;
            let next = if let Some(i) = returned {
                atom64(self.slot(i)).store(index as u64, Relaxed);
                i
            } else {
                if index == EMPTY {
                    return EMPTY;
                }
                atom64(self.slot(index)).load(Relaxed) as u32
            };
            let tagged = (old & 0xffffffff00000000).wrapping_add(1 << 32) | next as u64;
            match head.compare_exchange_weak(old, tagged, AcqRel, Acquire) {
                Ok(_) => return index,
                Err(current) => old = current,
            }
        }
    }
    unsafe fn equal(&self, i: u32, n: u32, frames: *const u64, by_hash: bool) -> bool {
        if by_hash {
            return true;
        }
        let slot = self.slot(i);
        atom64(slot).load(Relaxed) as u32 == n
            && (0..n as usize).all(|j| {
                atom64(slot.add(j + 1)).load(Acquire) == ptr::read_unaligned(frames.add(j))
            })
    }
}
#[forbid(unsafe_code)]
pub(crate) fn layout(n: u32, depth: u32) -> Option<(u32, u32, usize)> {
    let pool = n.checked_add(64).filter(|&p| n != 0 && p < EMPTY)?;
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
pub(crate) fn write_layout(
    n: u32,
    d: u32,
    out: (Option<&mut u32>, Option<&mut u32>, Option<&mut u64>),
) -> u8 {
    let ((Some(p), Some(s), Some(b)), Some((pool, stride, len))) = (out, layout(n, d)) else {
        return 0;
    };
    (*p, *s, *b) = (pool, stride, len as u64);
    1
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
pub(crate) unsafe fn init(m: &StackTraceMap) {
    for i in 0..m.max_entries {
        m.bucket(i).store(EMPTY as u64, Relaxed);
    }
    for i in 0..m.pool_size {
        let next = if i + 1 < m.pool_size { i + 1 } else { EMPTY };
        atom64(m.slot(i)).store(next as u64, Relaxed);
    }
    atom64(m.free_head).store(0, Relaxed);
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
    let bucket = m.bucket(id);
    let current = bucket.load(Acquire) as u32;
    if current != EMPTY {
        if m.equal(current, n, frames, fast != 0) {
            return id as i64;
        }
        if reuse == 0 {
            return -EEXIST;
        }
    }
    let index = m.transfer(None);
    if index == EMPTY {
        return -E2BIG;
    }
    let slot = m.slot(index);
    atom64(slot).store(n as u64, Relaxed);
    for i in 0..m.max_stack_entries as usize {
        let value = if i < n as usize {
            ptr::read_unaligned(frames.add(i))
        } else {
            0
        };
        atom64(slot.add(i + 1)).store(value, Relaxed);
    }
    if reuse == 0 {
        if let Err(old) = bucket.compare_exchange(EMPTY as u64, index as u64, AcqRel, Acquire) {
            m.transfer(Some(index));
            return if m.equal(old as u32, n, frames, fast != 0) {
                id as i64
            } else {
                -EEXIST
            };
        }
    } else {
        let old = bucket.swap(index as u64, AcqRel) as u32;
        if old != EMPTY {
            m.transfer(Some(old));
        }
    }
    id as i64
}
pub(crate) unsafe fn lookup(m: &StackTraceMap, key: u32) -> *mut u64 {
    if key >= m.max_entries {
        return ptr::null_mut();
    }
    let index = m.bucket(key).load(Acquire) as u32;
    if index == EMPTY {
        ptr::null_mut()
    } else {
        m.slot(index).add(1)
    }
}
pub(crate) unsafe fn remove(m: &StackTraceMap, key: u32, out: *mut u64) -> i64 {
    if key >= m.max_entries {
        return -ENOENT;
    }
    let index = m.bucket(key).swap(EMPTY as u64, AcqRel) as u32;
    if index == EMPTY {
        return -ENOENT;
    }
    if !out.is_null() {
        for i in 0..m.max_stack_entries as usize {
            ptr::write_unaligned(out.add(i), atom64(m.slot(index).add(i + 1)).load(Acquire));
        }
    }
    m.transfer(Some(index));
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
        if m.bucket(i).load(Acquire) != EMPTY as u64 {
            ptr::write_unaligned(next, i);
            return 0;
        }
    }
    -ENOENT
}
