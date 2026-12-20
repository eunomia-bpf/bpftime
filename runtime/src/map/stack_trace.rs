//! Lock-free stack traces over caller-owned storage; frame inputs may be unaligned.
use crate::ffi::StackTraceMap;
use core::{
    ptr,
    sync::atomic::{AtomicU64, Ordering::*},
};
const EMPTY: u32 = u32::MAX;
impl StackTraceMap {
    unsafe fn slot(&self, i: u32) -> *mut u64 {
        self.slots.add(i as usize * self.stride as usize)
    }
    unsafe fn bucket(&self, i: u32) -> &AtomicU64 {
        AtomicU64::from_ptr(self.buckets.add(i as usize))
    }
    // An ABA tag protects free-list publication; slots are never unmapped.
    unsafe fn transfer(&self, returned: Option<u32>) -> u32 {
        let head = AtomicU64::from_ptr(self.free_head);
        let mut old = head.load(Acquire);
        loop {
            let index = old as u32;
            let next = if let Some(i) = returned {
                AtomicU64::from_ptr(self.slot(i)).store(index as u64, Relaxed);
                i
            } else {
                if index == EMPTY {
                    return EMPTY;
                }
                AtomicU64::from_ptr(self.slot(index)).load(Relaxed) as u32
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
        AtomicU64::from_ptr(slot).load(Relaxed) as u32 == n
            && (0..n as usize).all(|j| {
                AtomicU64::from_ptr(slot.add(j + 1)).load(Acquire)
                    == ptr::read_unaligned(frames.add(j))
            })
    }
}
pub(crate) unsafe fn bpftime_rs_stacktrace_layout(
    entries: u32,
    depth: u32,
    pool: *mut u32,
    stride: *mut u32,
    bytes: *mut u64,
) -> u8 {
    let Some(p) = entries
        .checked_add(64)
        .filter(|p| entries != 0 && *p < EMPTY)
    else {
        return 0;
    };
    let Some(s) = depth.checked_add(1) else {
        return 0;
    };
    let Some(b) = (p as usize)
        .checked_mul(s as usize)
        .and_then(|w| w.checked_mul(8))
    else {
        return 0;
    };
    ptr::write(pool, p);
    ptr::write(stride, s);
    ptr::write(bytes, b as u64);
    1
}
pub(crate) unsafe fn bpftime_rs_stacktrace_init(h: *mut StackTraceMap) {
    let m = &*h;
    for i in 0..m.max_entries {
        m.bucket(i).store(EMPTY as u64, Relaxed);
    }
    for i in 0..m.pool_size {
        let next = if i + 1 < m.pool_size { i + 1 } else { EMPTY };
        AtomicU64::from_ptr(m.slot(i)).store(next as u64, Relaxed);
    }
    AtomicU64::from_ptr(m.free_head).store(0, Relaxed);
}
fn combine(seed: u64, value: u64) -> u64 {
    seed ^ value
        .wrapping_add(0x9e3779b97f4a7c15)
        .wrapping_add(seed << 6)
        .wrapping_add(seed >> 2)
}
pub(crate) unsafe fn bpftime_rs_hash_stack_frames(frames: *const u64, count: usize) -> u64 {
    (0..count).fold(combine(0, count as u64), |seed, i| {
        combine(seed, ptr::read_unaligned(frames.add(i)))
    })
}
pub(crate) unsafe fn bpftime_rs_stacktrace_fill(
    h: *mut StackTraceMap,
    frames: *const u64,
    count: usize,
    reuse: u8,
    fast: u8,
) -> i64 {
    let m = &*h;
    if m.max_entries == 0 {
        return -22;
    }
    let n = count.min(m.max_stack_entries as usize) as u32;
    let id = bpftime_rs_hash_stack_frames(frames, count)
        .checked_rem(m.max_entries as u64)
        .unwrap_or(0) as u32;
    let bucket = m.bucket(id);
    let current = bucket.load(Acquire) as u32;
    if current != EMPTY {
        if m.equal(current, n, frames, fast != 0) {
            return id as i64;
        }
        if reuse == 0 {
            return -17;
        }
    }
    let index = m.transfer(None);
    if index == EMPTY {
        return -7;
    }
    let slot = m.slot(index);
    AtomicU64::from_ptr(slot).store(n as u64, Relaxed);
    for i in 0..m.max_stack_entries as usize {
        let value = if i < n as usize {
            ptr::read_unaligned(frames.add(i))
        } else {
            0
        };
        AtomicU64::from_ptr(slot.add(i + 1)).store(value, Relaxed);
    }
    if reuse == 0 {
        if let Err(old) = bucket.compare_exchange(EMPTY as u64, index as u64, AcqRel, Acquire) {
            m.transfer(Some(index));
            return if m.equal(old as u32, n, frames, fast != 0) {
                id as i64
            } else {
                -17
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
pub(crate) unsafe fn bpftime_rs_stacktrace_lookup(h: *mut StackTraceMap, key: u32) -> *mut u64 {
    let m = &*h;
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
pub(crate) unsafe fn bpftime_rs_stacktrace_remove(
    h: *mut StackTraceMap,
    key: u32,
    out: *mut u64,
) -> i64 {
    let m = &*h;
    if key >= m.max_entries {
        return -2;
    }
    let index = m.bucket(key).swap(EMPTY as u64, AcqRel) as u32;
    if index == EMPTY {
        return -2;
    }
    if !out.is_null() {
        for i in 0..m.max_stack_entries as usize {
            ptr::write_unaligned(
                out.add(i),
                AtomicU64::from_ptr(m.slot(index).add(i + 1)).load(Acquire),
            );
        }
    }
    m.transfer(Some(index));
    0
}
pub(crate) unsafe fn bpftime_rs_stacktrace_next_key(
    h: *mut StackTraceMap,
    key: *const u32,
    next: *mut u32,
) -> i64 {
    let m = &*h;
    if next.is_null() {
        return -22;
    }
    let start = if key.is_null() {
        0
    } else {
        let k = ptr::read_unaligned(key);
        if k >= m.max_entries {
            return -2;
        }
        k + 1
    };
    for i in start..m.max_entries {
        if m.bucket(i).load(Acquire) != EMPTY as u64 {
            ptr::write_unaligned(next, i);
            return 0;
        }
    }
    -2
}
