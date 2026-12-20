//! Queue/stack operations over caller-owned storage; callers hold the existing robust mutex.
use crate::ffi::QueueStackMap;
use crate::sys::{load64, store64, E2BIG, EINVAL, ENOENT};
use core::ptr;
#[forbid(unsafe_code)]
impl QueueStackMap {
    fn valid(&self) -> bool {
        !self.data.is_null() && !self.state.is_null()
    }

    fn index(&self, head: u32, offset: u32) -> u32 {
        (head as u64 + offset as u64)
            .checked_rem(self.max_entries as u64)
            .unwrap_or(0) as u32
    }
    fn slot(&self, index: u32) -> *mut u8 {
        self.data
            .wrapping_add(index as usize * self.value_size as usize)
    }
}
pub(crate) unsafe fn bpftime_rs_queue_stack_push(
    h: *mut QueueStackMap,
    value: *const u8,
    flags: u64,
) -> i64 {
    let Some(m) = h.as_ref().filter(|m| m.valid()) else {
        return -EINVAL;
    };
    if value.is_null() || m.value_size == 0 || m.max_entries == 0 || (flags != 0 && flags != 2) {
        return -EINVAL;
    }
    let s = load64(m.state);
    let (head, count) = (s as u32, (s >> 32) as u32);
    let (slot, next, size) = if count == m.max_entries {
        if flags != 2 {
            return -E2BIG;
        }
        (head, m.index(head, 1), count)
    } else {
        (m.index(head, count), head, count + 1)
    };
    ptr::copy_nonoverlapping(value, m.slot(slot), m.value_size as usize);
    store64(m.state, (size as u64) << 32 | next as u64);
    0
}
pub(crate) unsafe fn bpftime_rs_queue_stack_read(
    h: *mut QueueStackMap,
    value: *mut u8,
    pop: u8,
) -> i64 {
    let Some(m) = h.as_ref().filter(|m| m.valid()) else {
        return -EINVAL;
    };
    if m.value_size == 0 || m.max_entries == 0 {
        return -ENOENT;
    }
    let s = load64(m.state);
    let (head, count) = (s as u32, (s >> 32) as u32);
    if count == 0 {
        return -ENOENT;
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
        store64(m.state, ((count - 1) as u64) << 32 | next as u64);
    }
    0
}
pub(crate) unsafe fn bpftime_rs_queue_stack_lookup(h: *mut QueueStackMap) -> *mut u8 {
    let Some(m) = h.as_ref().filter(|m| m.valid()) else {
        return ptr::null_mut();
    };
    let s = load64(m.state);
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
    h.as_ref()
        .filter(|m| !m.state.is_null())
        .map_or(0, |m| load64(m.state) >> 32)
}
