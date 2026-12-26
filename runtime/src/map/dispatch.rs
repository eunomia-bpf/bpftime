// SPDX-License-Identifier: MIT
//! Resolve map families, access policy, and userspace sizing before touching SHM.
use super::{MapAttr, MapPlan};
use crate::sys::{platform, E2BIG, EINVAL, ENOTSUP, EOPNOTSUPP, EPERM};
pub(crate) const HASH: i32 = 1;
pub const ARRAY: i32 = 2;
pub const PROG_ARRAY: i32 = 3;
pub(crate) const PERF_EVENT_ARRAY: i32 = 4;
pub(crate) const PERCPU_HASH: i32 = 5;
pub(crate) const PERCPU_ARRAY: i32 = 6;
pub(crate) const STACK_TRACE: i32 = 7;
pub(crate) const LRU_HASH: i32 = 9;
pub(crate) const LRU_PERCPU_HASH: i32 = 10;
pub(crate) const LPM_TRIE: i32 = 11;
pub(crate) const ARRAY_OF_MAPS: i32 = 12;
pub(crate) const HASH_OF_MAPS: i32 = 13;
pub(crate) const QUEUE: i32 = 22;
pub(crate) const STACK: i32 = 23;
pub const RINGBUF: i32 = 27;
pub(crate) const BLOOM_FILTER: i32 = 30;
// Map type offsets for kernel-backed (1001/1002/1004/1006) and GPU maps (1501..=1527).
pub(crate) const KERNEL_USER_ARRAY: i32 = 1002;
// Preserve the shared plan tag for the device family (first map type).
pub(crate) const DEVICE_MAP: i32 = 1501;
pub const GPU_KERNEL_SHARED_ARRAY_MAP: i32 = 1504;
pub(crate) const MAP_TYPE_MAX: i32 = 2048;
// Extension callbacks own their state by id, without an SHM implementation pointer.
pub(crate) const EXTENSION: i32 = MAP_TYPE_MAX;
const RDONLY: u64 = 8;
const WRONLY: u64 = 16;
const FD_ACCESS: u64 = RDONLY | WRONLY;
pub fn is_gpu(t: i32) -> bool {
    matches!(t, DEVICE_MAP..=GPU_KERNEL_SHARED_ARRAY_MAP | 1512..=1513 | 1527)
}
/// Per-CPU values are 8-byte aligned, matching the bpf syscall layout.
pub(crate) fn stride(size: u32) -> usize {
    (size as usize).next_multiple_of(8)
}
pub(crate) fn plan(a: MapAttr, page: usize, id: i32) -> Result<MapPlan, i32> {
    let (t, key, size, n, flags) = (a.ty, a.key_size, a.value_size, a.max_ents, a.flags);
    let mut plan = MapPlan::default();
    (plan.id, plan.ty, plan.key, plan.size, plan.entries) = (id, t, key, size, n);
    (plan.flags, plan.lru) = (flags, matches!(t, LRU_HASH | LRU_PERCPU_HASH));
    if matches!(t, PERCPU_ARRAY | PERCPU_HASH | LRU_PERCPU_HASH) {
        plan.ncpu = platform::bpftime_possible_cpus() as u32;
        plan.slots = (platform::bpftime_vcpu_slot_count() as u32).max(plan.ncpu);
    }
    // Map flags: 1=NO_PREALLOC, 2=NO_COMMON_LRU, 4=NUMA, 64=ZERO_SEED, 128|256=PROG_ACCESS.
    let bad = |ok: u64| {
        flags & !(4 | FD_ACCESS | 384 | ok) != 0
            || flags & FD_ACCESS == FD_ACCESS
            || flags & 384 == 384
    };
    let (invalid, empty) = (-EINVAL as i32, size == 0 || n == 0);
    if t == LRU_PERCPU_HASH {
        return_if!(bad(1 | 2 | 64), Err(invalid));
        // Preserve hashtab.c error precedence and the kernel's internal ENOTSUPP.
        return_if!(flags & 1 != 0, Err(-524));
        return_if!(flags & 2 != 0, Err(-ENOTSUP as i32));
        return_if!(empty || key == 0 || flags & 4 != 0, Err(invalid));
        let limit = 32768usize.checked_next_multiple_of(page).unwrap_or(0);
        return_if!(stride(size) > limit, Err(-E2BIG as i32));
    }
    plan.backend = match t {
        t if !(0..MAP_TYPE_MAX).contains(&t) => return Err(-EOPNOTSUPP as i32),
        // The syscall path copies exactly one 32-bit inner map id.
        HASH_OF_MAPS | ARRAY_OF_MAPS if size != 4 => return Err(invalid),
        PROG_ARRAY | PERF_EVENT_ARRAY if key != 4 || size != 4 => return Err(invalid),
        ARRAY | PERCPU_ARRAY | PERF_EVENT_ARRAY | PROG_ARRAY | ARRAY_OF_MAPS => ARRAY,
        HASH | PERCPU_HASH | LRU_HASH | LRU_PERCPU_HASH | HASH_OF_MAPS | DEVICE_MAP => HASH,
        QUEUE | STACK if key != 0 || empty || bad(0) => return Err(invalid),
        QUEUE | STACK => QUEUE,
        BLOOM_FILTER if key != 0 || empty || a.map_extra > 15 => return Err(invalid),
        BLOOM_FILTER => {
            plan.hashes = if a.map_extra == 0 {
                5
            } else {
                a.map_extra as u8
            };
            BLOOM_FILTER
        }
        RINGBUF if !n.is_power_of_two() => return Err(invalid),
        STACK_TRACE if key != 4 || !size.is_multiple_of(8) || n == 0 => return Err(invalid),
        1001 | KERNEL_USER_ARRAY | 1004 | 1006 => KERNEL_USER_ARRAY,
        t if is_gpu(t) => DEVICE_MAP,
        STACK_TRACE | RINGBUF | LPM_TRIE => t,
        _ => EXTENSION,
    };
    let count = n as usize;
    plan.bytes = match plan.backend {
        ARRAY | QUEUE => count
            .checked_mul(plan.width(plan.slots))
            .ok_or(-E2BIG as i32)?,
        STACK_TRACE => count.checked_mul(size as usize + 8).ok_or(invalid)?,
        RINGBUF => 2 * (page + count),
        BLOOM_FILTER => (super::bloom_filter::bits_needed(n, plan.hashes.into()) / 8) as usize,
        _ => 0,
    };
    Ok(plan)
}
impl MapPlan {
    // -1 requests the whole syscall value. Only helpers can select a private vCPU.
    #[inline(always)]
    pub(crate) fn slot_offset(&self, row: u32, cpu: i32) -> Result<usize, i64> {
        if self.slots == 0 {
            return_if!(self.ty == PERCPU_ARRAY, Err(-EINVAL));
            return Ok(row as usize * self.size as usize);
        }
        let cpu = match cpu {
            -1 => 0,
            i32::MIN => platform::my_sched_getcpu(),
            i => i,
        } as u32;
        return_if!(cpu >= self.slots, Err(-EINVAL));
        // The reservation covers entries * slots * stride.
        Ok((row as usize * self.slots as usize + cpu as usize) * stride(self.size))
    }
    #[inline(always)]
    pub(crate) fn width(&self, slots: u32) -> usize {
        // LP64, at most 1024 physical and 512 async slots per value.
        return_if!(slots == 0, self.size as usize);
        stride(self.size) * slots as usize
    }
    /// Validate fd access and select the map family for this operation.
    /// op: 0=lookup, 1=update, 2=delete, 3=lookup_and_delete, 4=next_key, 5=push, 6=peek, 7=pop.
    #[inline(always)]
    pub(crate) fn route(&self, op: u32, sys: bool, out: bool) -> Result<i32, i64> {
        const DENY: [u64; 8] = [
            WRONLY, RDONLY, RDONLY, FD_ACCESS, WRONLY, RDONLY, WRONLY, FD_ACCESS,
        ];
        let deny = *DENY.get(op as usize).ok_or(-EINVAL)?;
        return_if!(sys && self.flags & deny != 0, Err(-EPERM));
        let (b, t) = (self.backend, self.ty);
        match (b, op) {
            (_, 1 | 2) if !sys && matches!(t, ARRAY_OF_MAPS | HASH_OF_MAPS) => Err(-EINVAL),
            // Only lookups distinguish hash variants. Mutations share one striped table.
            (HASH, 0) if t == HASH_OF_MAPS => Ok(t),
            (HASH, 3) | (QUEUE, 3 | 6 | 7) if t != HASH_OF_MAPS => out.then_some(b).ok_or(-EINVAL),
            (QUEUE, 2 | 4) => Err(-EINVAL),
            (STACK_TRACE, 1) => Err(-ENOTSUP),
            (STACK_TRACE, 3) | (QUEUE, 5) | (BLOOM_FILTER, 5 | 6) => Ok(b),
            (_, 3 | 5..=7) => Err(-ENOTSUP),
            (BLOOM_FILTER, 0 | 2 | 4) => Err(-EOPNOTSUPP),
            _ => Ok(b),
        }
    }
}
pub(crate) fn value_size(t: i32, size: u32, ncpu: u32, gpu_threads: u64) -> Result<u32, i32> {
    let (width, count) = match t {
        PERCPU_ARRAY | PERCPU_HASH | LRU_PERCPU_HASH => (stride(size) as u64, u64::from(ncpu)),
        1502 | 1512 => (u64::from(size), gpu_threads),
        _ => return Ok(size),
    };
    let bytes = width.checked_mul(count).and_then(|n| u32::try_from(n).ok());
    bytes.ok_or(-EINVAL as i32)
}
#[test]
fn op_policy_and_value_sizing() {
    for (op, ty, backend, flags, sys, out, error) in [
        (0, HASH, HASH, WRONLY, true, false, EPERM),
        (1, ARRAY_OF_MAPS, ARRAY, 0, false, true, EINVAL),
        (3, HASH_OF_MAPS, HASH, 0, true, true, ENOTSUP),
        (3, HASH, HASH, 0, true, false, EINVAL),
        (7, BLOOM_FILTER, BLOOM_FILTER, 0, false, true, ENOTSUP),
    ] {
        let plan = MapPlan {
            ty,
            backend,
            flags,
            ..Default::default()
        };
        assert_eq!(plan.route(op, sys, out), Err(-error));
    }
    assert_eq!(value_size(PERCPU_ARRAY, 5, 4, 0), Ok(32));
    assert_eq!(value_size(1502, 8, 0, 16), Ok(128));
    assert_eq!(
        value_size(PERCPU_ARRAY, u32::MAX, 2, 0),
        Err(-EINVAL as i32)
    );
    assert_eq!(value_size(1502, 8, 0, u64::MAX), Err(-EINVAL as i32));
}
