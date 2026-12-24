//! The existing map lock covers both the data and the packed head/count.
use super::{dispatch::STACK, Data};
use crate::{
    sys::{ShmSlice, E2BIG, EINVAL, ENOENT},
    MapPlan,
};
use core::sync::atomic::{AtomicU64, Ordering::*};
impl MapPlan {
    pub(crate) fn front<'a>(&self, data: ShmSlice<'a>, state: u64) -> Option<ShmSlice<'a>> {
        let (head, count) = (state as u32, (state >> 32) as u32);
        return_if!(
            head >= self.entries || count == 0 || count > self.entries,
            None
        );
        let i = if self.ty == STACK {
            self.index(head, count - 1)
        } else {
            head
        };
        Some(data.range(i as usize * self.size as usize, self.size as usize))
    }
    fn index(&self, head: u32, offset: u32) -> u32 {
        let sum = head as u64 + offset as u64;
        sum.checked_sub(self.entries as u64).unwrap_or(sum) as u32
    }
    #[allow(unsafe_code)]
    pub(crate) unsafe fn queue(
        &self,
        data: ShmSlice,
        state: &AtomicU64,
        value: Data,
        op: u32,
        flags: u64,
    ) -> i64 {
        let old = state.load(Acquire);
        let (head, count) = (old as u32, (old >> 32) as u32);
        let (next, n) = if matches!(op, 1 | 5) {
            return_if!(
                value.is_null()
                    || !matches!(flags, 0 | 2)
                    || head >= self.entries
                    || count > self.entries,
                -EINVAL
            );
            let full = count == self.entries;
            return_if!(full && flags != 2, -E2BIG);
            let size = self.size as usize;
            let dst = data.range(self.index(head, count) as usize * size, size);
            unsafe { crate::sys::atomic_store_bytes(dst.ptr(), value, dst.0.len()) };
            if full {
                (self.index(head, 1), count)
            } else {
                (head, count + 1)
            }
        } else {
            let src = some_or_return!(self.front(data, old), -ENOENT);
            if !value.is_null() {
                unsafe { crate::sys::atomic_load_bytes(src.ptr(), value, src.0.len()) }
            }
            return_if!(op == 6, 0);
            (self.index(head, u32::from(self.ty != STACK)), count - 1)
        };
        state.store((n as u64) << 32 | next as u64, Release);
        0
    }
}
