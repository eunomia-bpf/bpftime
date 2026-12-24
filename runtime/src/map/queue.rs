//! The existing map lock covers both the data and the packed head/count.
use super::{dispatch::STACK, Data};
use crate::sys::{atomic_load_bytes, atomic_store_bytes, E2BIG, EINVAL, ENOENT};
use crate::Slab;
use core::sync::atomic::Ordering::*;
impl Slab {
    #[allow(unsafe_code)]
    pub(crate) unsafe fn queue(&self, value: Data, op: u32, flags: u64) -> Result<Data, i64> {
        let lock = self.locks().first().ok_or(-EINVAL)?;
        let _guard = lock.acquire().map_err(i64::from)?;
        let (p, state) = (&self.plan, &self.state);
        let old = state.load(Acquire);
        let (head, count) = (old as u32, (old >> 32) as u32);
        let push = matches!(op, 1 | 5);
        let invalid = head >= p.entries || count > p.entries;
        let full = count == p.entries;
        let stack = p.ty == STACK;
        let (offset, advance, n) = if push {
            return_if!(invalid || value.is_null() || flags & !2 != 0, Err(-EINVAL));
            return_if!(full && flags != 2, Err(-E2BIG));
            (count, full, count + u32::from(!full))
        } else {
            return_if!(invalid || count == 0, Err(-ENOENT));
            (if stack { count - 1 } else { 0 }, !stack, count - 1)
        };
        let index = |i: u32| {
            let sum = head as u64 + i as u64;
            sum.checked_sub(p.entries as u64).unwrap_or(sum)
        };
        let size = p.size as usize;
        let p = self.bytes().range(index(offset) as usize * size, size);
        return_if!(p.0.is_empty(), Err(-EINVAL));
        return_if!(op == 0, Ok(p.ptr()));
        if push {
            unsafe { atomic_store_bytes(p.ptr(), value, size) };
        } else if !value.is_null() {
            unsafe { atomic_load_bytes(p.ptr(), value, size) }
        }
        if op != 6 {
            state.store((n as u64) << 32 | index(advance.into()), Release);
        }
        Ok(p.ptr())
    }
}
