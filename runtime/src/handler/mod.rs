// SPDX-License-Identifier: MIT
//! Resolve operations before the ABI boundary touches any shared bytes.
#![forbid(unsafe_code)]
use crate::ffi::MapPlan;
use crate::map::{array::stride, dispatch::*};
use crate::sys::{platform, EINVAL, ENOTSUP, EOPNOTSUPP};

impl MapPlan {
    #[inline]
    pub(crate) fn route(&self, op: u32, sys: bool, out: bool) -> Result<i32, i64> {
        let rc = check_op(op, self.ty, self.backend, self.flags, sys, out);
        if rc != 0 {
            return Err(rc as i64);
        }
        Ok(match self.backend {
            // Preserve the concrete lookup path for hash variants. All
            // mutations use the same striped table.
            HASH if op == 0 && self.ty == HASH_OF_MAPS => HASH_OF_MAPS,
            HASH if op == 0 && !sys && self.slots != 0 => PERCPU_HASH,
            ARRAY if op == 4 && self.non_linux_libbpf && self.ty == PROG_ARRAY => self.ty,
            QUEUE if matches!(op, 2 | 4) => return Err(-EINVAL),
            BLOOM_FILTER if !matches!(op, 1 | 5 | 6) => return Err(-EOPNOTSUPP),
            STACK_TRACE if op == 1 => return Err(-ENOTSUP),
            backend => backend,
        })
    }
    // Private vCPU slots never cross the syscall boundary.
    #[inline(always)]
    pub(crate) fn hash_slice(
        &self,
        op: u32,
        sys: bool,
        flags: u64,
    ) -> Result<(u64, usize, usize), i64> {
        if op != 1 {
            return Ok((0, 0, self.ncpu as usize * stride(self.size)));
        }
        let f = if self.slots == 0 {
            flags
        } else {
            flags as u32 as u64
        };
        if f > 2 {
            return Err(-EINVAL);
        }
        if self.slots == 0 {
            return Ok((f, 0, self.size as usize));
        }
        let width = stride(self.size);
        if sys {
            return Ok((f, 0, self.ncpu as usize * width));
        }
        let cpu = platform::my_sched_getcpu() as u32;
        if cpu >= self.slots {
            return Err(-EINVAL);
        }
        Ok((f, cpu as usize * width, self.size as usize))
    }
}
