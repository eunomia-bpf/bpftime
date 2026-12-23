//! Queue/stack operations over caller-owned storage; callers hold the existing robust mutex.
use crate::sys::{atomic_load_bytes, atomic_store_bytes, load64, store64, E2BIG, EINVAL, ENOENT};
use crate::QueueStackMap;
use core::ptr;
impl QueueStackMap {
    fn positions(&self, state: u64) -> Option<(u32, u32)> {
        let (head, count) = (state as u32, (state >> 32) as u32);
        (head < self.max_entries && count <= self.max_entries).then_some((head, count))
    }
    fn index(&self, head: u32, offset: u32) -> u32 {
        // Both operands are at most one lap, and head is strictly below capacity.
        let sum = head as u64 + offset as u64;
        sum.checked_sub(self.max_entries as u64).unwrap_or(sum) as u32
    }
    pub(crate) fn front(&self, state: u64) -> *mut u8 {
        let (head, count) = some_or_return!(self.positions(state), ptr::null_mut());
        return_if!(count == 0, ptr::null_mut());
        return_if!(!self.is_stack, self.slot(head));
        self.slot(self.index(head, count - 1))
    }
    fn slot(&self, index: u32) -> *mut u8 {
        self.data
            .wrapping_add(index as usize * self.value_size as usize)
    }
}
#[allow(unsafe_code)]
pub(crate) unsafe fn push(h: *mut QueueStackMap, value: *const u8, flags: u64) -> i64 {
    let m = some_or_return!(unsafe { h.as_ref() }, -EINVAL);
    return_if!(value.is_null() || !matches!(flags, 0 | 2), -EINVAL);
    return_if!(m.data.is_null() || m.state.is_null(), -EINVAL);
    return_if!(m.value_size == 0 || m.max_entries == 0, -EINVAL);
    let (head, count) = some_or_return!(m.positions(unsafe { load64(m.state) }), -EINVAL);
    let (slot, next, size) = if count == m.max_entries {
        return_if!(flags != 2, -E2BIG);
        (head, m.index(head, 1), count)
    } else {
        (m.index(head, count), head, count + 1)
    };
    unsafe { atomic_store_bytes(m.slot(slot), value, m.value_size as usize) };
    unsafe { store64(m.state, (size as u64) << 32 | next as u64) };
    0
}
#[allow(unsafe_code)]
pub(crate) unsafe fn read(m: &QueueStackMap, value: *mut u8, pop: bool) -> i64 {
    let s = unsafe { load64(m.state) };
    let src = m.front(s);
    return_if!(src.is_null(), -ENOENT);
    if !value.is_null() {
        unsafe { atomic_load_bytes(src, value, m.value_size as usize) };
    }
    if pop {
        let (head, count) = (s as u32, (s >> 32) as u32);
        let next = if !m.is_stack { m.index(head, 1) } else { head };
        unsafe { store64(m.state, ((count - 1) as u64) << 32 | next as u64) };
    }
    0
}
