// SPDX-License-Identifier: MIT
//! Resolve operations before the ABI boundary touches any shared bytes.
pub(crate) mod ring;
pub(crate) mod storage;
pub(crate) mod table;
use crate::map::{array::stride, MapPlan};
use crate::sys::{platform, EINVAL};
impl MapPlan {
    // -1 requests the whole syscall value. Only helpers can select a private vCPU.
    #[inline(always)]
    pub(crate) fn cpu_offset(&self, cpu: i32) -> Result<usize, i64> {
        let cpu = match cpu {
            -1 => 0,
            i32::MIN => platform::my_sched_getcpu(),
            i => i,
        } as u32;
        return_if!(cpu >= self.slots, Err(-EINVAL));
        Ok(cpu as usize * stride(self.size))
    }
}
