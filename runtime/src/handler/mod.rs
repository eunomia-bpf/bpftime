// SPDX-License-Identifier: MIT
//! Resolve operations before the ABI boundary touches any shared bytes.
pub(crate) mod ring;
pub(crate) mod storage;
pub(crate) mod table;
use crate::map::MapPlan;
use crate::map::{array::stride, dispatch::*};
use crate::sys::{platform, EINVAL, ENOTSUP, EOPNOTSUPP};
#[forbid(unsafe_code)]
impl MapPlan {
    #[inline]
    pub(crate) fn route(&self, op: u32, sys: bool, out: bool) -> Result<i32, i64> {
        let rc = check_op(op, self.ty, self.backend, self.flags, sys, out);
        return_if!(rc != 0, Err(rc as i64));
        Ok(match self.backend {
            // Preserve the concrete lookup path for hash variants. All
            // mutations use the same striped table.
            HASH if op == 0 && self.ty == HASH_OF_MAPS => HASH_OF_MAPS,
            HASH if op == 0 && !sys && self.slots != 0 => PERCPU_HASH,
            QUEUE if matches!(op, 2 | 4) => return Err(-EINVAL),
            BLOOM_FILTER if !matches!(op, 1 | 5 | 6) => return Err(-EOPNOTSUPP),
            STACK_TRACE if op == 1 => return Err(-ENOTSUP),
            backend => backend,
        })
    }
    // Private vCPU slots never cross the syscall boundary.
    #[inline(always)]
    pub(crate) fn hash_slice(&self, sys: bool, mut f: u64) -> Result<(u64, usize, usize), i64> {
        if self.slots != 0 {
            f = f as u32 as u64;
        }
        return_if!(f > 2, Err(-EINVAL));
        return_if!(self.slots == 0, Ok((f, 0, self.size as usize)));
        let width = stride(self.size);
        return_if!(sys, Ok((f, 0, self.ncpu as usize * width)));
        let cpu = platform::my_sched_getcpu() as u32;
        return_if!(cpu >= self.slots, Err(-EINVAL));
        Ok((f, cpu as usize * width, self.size as usize))
    }
}
