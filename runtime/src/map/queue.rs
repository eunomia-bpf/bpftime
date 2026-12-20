//! Queue/stack operations over caller-owned storage; callers hold the existing robust mutex.
use crate::ffi::QueueStackMap;
use core::{
    ptr,
    sync::atomic::{AtomicU64, Ordering::*},
};
impl QueueStackMap {
    unsafe fn state(&self) -> &AtomicU64 {
        AtomicU64::from_ptr(self.state)
    }
    fn index(&self, head: u32, offset: u32) -> u32 {
        (head as u64 + offset as u64)
            .checked_rem(self.max_entries as u64)
            .unwrap_or(0) as u32
    }
    unsafe fn slot(&self, index: u32) -> *mut u8 {
        self.data.add(index as usize * self.value_size as usize)
    }
}
pub(crate) unsafe fn bpftime_rs_queue_stack_push(
    h: *mut QueueStackMap,
    value: *const u8,
    flags: u64,
) -> i64 {
    let m = &*h;
    if value.is_null() || m.value_size == 0 || m.max_entries == 0 || (flags != 0 && flags != 2) {
        return -22;
    }
    let s = m.state().load(Acquire);
    let (head, count) = (s as u32, (s >> 32) as u32);
    let (slot, next, size) = if count == m.max_entries {
        if flags != 2 {
            return -7;
        }
        (head, m.index(head, 1), count)
    } else {
        (m.index(head, count), head, count + 1)
    };
    ptr::copy_nonoverlapping(value, m.slot(slot), m.value_size as usize);
    m.state().store((size as u64) << 32 | next as u64, Release);
    0
}
pub(crate) unsafe fn bpftime_rs_queue_stack_read(
    h: *mut QueueStackMap,
    value: *mut u8,
    pop: u8,
) -> i64 {
    let m = &*h;
    if m.value_size == 0 || m.max_entries == 0 {
        return -2;
    }
    let s = m.state().load(Acquire);
    let (head, count) = (s as u32, (s >> 32) as u32);
    if count == 0 {
        return -2;
    }
    let slot = if m.is_stack == 0 {
        head
    } else {
        m.index(head, count - 1)
    };
    if !value.is_null() {
        ptr::copy_nonoverlapping(m.slot(slot), value, m.value_size as usize);
    }
    if pop != 0 {
        let next = if m.is_stack == 0 {
            m.index(head, 1)
        } else {
            head
        };
        m.state()
            .store(((count - 1) as u64) << 32 | next as u64, Release);
    }
    0
}
pub(crate) unsafe fn bpftime_rs_queue_stack_lookup(h: *mut QueueStackMap) -> *mut u8 {
    let m = &*h;
    let s = m.state().load(Acquire);
    let count = (s >> 32) as u32;
    if count == 0 || m.max_entries == 0 {
        return ptr::null_mut();
    }
    let slot = if m.is_stack == 0 {
        s as u32
    } else {
        m.index(s as u32, count - 1)
    };
    m.slot(slot)
}
pub(crate) unsafe fn bpftime_rs_queue_stack_current_size(h: *mut QueueStackMap) -> u64 {
    (*h).state().load(Acquire) >> 32
}
