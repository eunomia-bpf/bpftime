//! BPF queue and stack operations differ only at the removal end.
use super::{dispatch::STACK, Data};
use crate::sys::EINVAL;
use crate::Slab;
impl crate::sys::View<'_, Slab> {
    #[allow(unsafe_code)]
    pub(crate) unsafe fn queue(&self, value: Data, op: u32, flags: u64) -> Result<Data, i64> {
        use crate::shm::ring::Transfer;
        let action = match op {
            1 | 5 if value.is_null() || flags & !2 != 0 => return Err(-EINVAL),
            1 | 5 => Transfer::Push(flags == 2),
            0 | 6 => Transfer::Peek,
            _ => Transfer::Pop,
        };
        unsafe { self.transfer(value, action, self.plan.ty == STACK) }
    }
}
