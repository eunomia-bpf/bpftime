// SPDX-License-Identifier: MIT
//! Resolve map families, access policy, and userspace sizing before touching SHM.
use super::{array::stride, hash};
use super::{MapAttr, MapPlan};
use crate::sys::{platform, E2BIG, EINVAL, ENOTSUP, EOPNOTSUPP, EPERM};
pub(crate) const HASH: i32 = 1;
pub const ARRAY: i32 = 2;
pub const PROG_ARRAY: i32 = 3;
const PERF_EVENT_ARRAY: i32 = 4;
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
// Map type offsets for kernel-backed and GPU maps.
const KERNEL_USER_HASH: i32 = 1001;
pub(crate) const KERNEL_USER_ARRAY: i32 = 1002;
const KERNEL_USER_PERF_EVENT_ARRAY: i32 = 1004;
const KERNEL_USER_PERCPU_ARRAY: i32 = 1006;
// Preserve the shared plan tag for the device family (first map type).
pub(crate) const DEVICE_MAP: i32 = 1501;
const PERGPUTD_ARRAY_MAP: i32 = 1502;
const GPU_ARRAY_MAP: i32 = 1503;
pub const GPU_KERNEL_SHARED_ARRAY_MAP: i32 = 1504;
const PERGPUTD_ARRAY_HOST_MAP: i32 = 1512;
const GPU_ARRAY_HOST_MAP: i32 = 1513;
const GPU_RINGBUF_MAP: i32 = 1527;
pub(crate) const MAP_TYPE_MAX: i32 = 2048;

// Extension callbacks own their state by id, without an SHM implementation pointer.
pub(crate) const EXTENSION: i32 = MAP_TYPE_MAX;
const NO_PREALLOC: u64 = 1;
const NO_COMMON_LRU: u64 = 2;
const NUMA: u64 = 4;
const RDONLY: u64 = 8;
const WRONLY: u64 = 16;
const FD_ACCESS: u64 = RDONLY | WRONLY;
const ZERO_SEED: u64 = 64;
const PROG_ACCESS: u64 = 128 | 256;
pub fn is_gpu(t: i32) -> bool {
    [
        DEVICE_MAP,
        PERGPUTD_ARRAY_MAP,
        GPU_ARRAY_MAP,
        GPU_KERNEL_SHARED_ARRAY_MAP,
        PERGPUTD_ARRAY_HOST_MAP,
        GPU_ARRAY_HOST_MAP,
        GPU_RINGBUF_MAP,
    ]
    .contains(&t)
}
pub(crate) fn plan(a: MapAttr, page: usize) -> MapPlan {
    let (t, key, size, n) = (a.ty, a.key_size, a.value_size, a.max_ents);
    let flags = a.flags;
    let mut plan = MapPlan {
        ty: t,
        key,
        size,
        entries: n,
        flags,
        lru: matches!(t, LRU_HASH | LRU_PERCPU_HASH),
        ..MapPlan::default()
    };
    if matches!(t, PERCPU_ARRAY | PERCPU_HASH | LRU_PERCPU_HASH) {
        plan.ncpu = platform::bpftime_possible_cpus() as u32;
        plan.slots = (platform::bpftime_vcpu_slot_count() as u32).max(plan.ncpu);
    }
    let invalid = -EINVAL as i32;
    let bad_access = |allowed: u64| {
        flags & !(NUMA | FD_ACCESS | PROG_ACCESS | allowed) != 0
            || flags & FD_ACCESS == FD_ACCESS
            || flags & PROG_ACCESS == PROG_ACCESS
    };
    let empty = size == 0 || n == 0;
    plan.backend = match t {
        t if !(0..MAP_TYPE_MAX).contains(&t) => -EOPNOTSUPP as i32,
        // The syscall path copies exactly one 32-bit inner map id.
        HASH_OF_MAPS | ARRAY_OF_MAPS if size != 4 => invalid,
        PROG_ARRAY | PERF_EVENT_ARRAY if key != 4 || size != 4 => invalid,
        ARRAY | PERCPU_ARRAY | PERF_EVENT_ARRAY | PROG_ARRAY | ARRAY_OF_MAPS => {
            plan.array_kind = match t {
                PERCPU_ARRAY => 1,
                PERF_EVENT_ARRAY => 2,
                PROG_ARRAY => 3,
                ARRAY_OF_MAPS => 4,
                _ => 0,
            };
            ARRAY
        }
        LRU_PERCPU_HASH if bad_access(NO_PREALLOC | NO_COMMON_LRU | ZERO_SEED) => invalid,
        // Preserve hashtab.c error precedence and the kernel's internal ENOTSUPP.
        LRU_PERCPU_HASH if flags & NO_PREALLOC != 0 => -524,
        LRU_PERCPU_HASH if flags & NO_COMMON_LRU != 0 => -ENOTSUP as i32,
        LRU_PERCPU_HASH if empty || key == 0 || flags & NUMA != 0 => invalid,
        LRU_PERCPU_HASH => {
            let width = stride(size);
            let limit = 32768usize.checked_next_multiple_of(page).unwrap_or(0);
            if width > limit
                || width.checked_mul(plan.ncpu as usize).map_or(0, |total| {
                    hash::required_size(n as usize, key as usize, total, 1)
                }) == 0
            {
                -E2BIG as i32
            } else {
                HASH
            }
        }
        HASH | PERCPU_HASH | LRU_HASH | HASH_OF_MAPS => HASH,
        QUEUE | STACK | BLOOM_FILTER if key != 0 || empty => invalid,
        QUEUE | STACK if bad_access(0) => invalid,
        QUEUE | STACK => QUEUE,
        BLOOM_FILTER if a.map_extra > 15 => invalid,
        BLOOM_FILTER => {
            plan.hashes = if a.map_extra == 0 {
                5
            } else {
                a.map_extra as u8
            };
            BLOOM_FILTER
        }
        RINGBUF if !n.is_power_of_two() => invalid,
        STACK_TRACE if key != 4 || !size.is_multiple_of(8) || n == 0 => invalid,
        KERNEL_USER_HASH
        | KERNEL_USER_ARRAY
        | KERNEL_USER_PERF_EVENT_ARRAY
        | KERNEL_USER_PERCPU_ARRAY => KERNEL_USER_ARRAY,
        t if is_gpu(t) => DEVICE_MAP,
        STACK_TRACE | RINGBUF | LPM_TRIE => t,
        _ => EXTENSION,
    };
    let mut plan = plan.layout();
    if plan.bytes == 0 && (plan.backend == HASH || (plan.backend == ARRAY && !empty)) {
        plan.backend = -E2BIG as i32;
    }
    plan
}
impl MapPlan {
    pub(crate) fn width(&self) -> usize {
        if self.slots != 0 || self.array_kind == 1 {
            stride(self.size)
                .checked_mul(self.slots as usize)
                .unwrap_or(0)
        } else {
            self.size as usize
        }
    }
    pub(crate) fn layout(mut self) -> Self {
        let n = self.entries as usize;
        self.bytes = match self.backend {
            HASH => hash::required_size(n, self.key as usize, self.width(), self.lru.into()),
            ARRAY | QUEUE => n.checked_mul(self.width()).unwrap_or(0),
            _ => return self,
        };
        self
    }
}

/// Validate fd access flags and map-family compatibility for a map operation.
/// op: 0=lookup, 1=update, 2=delete, 3=lookup_and_delete, 4=next_key, 5=push, 6=peek, 7=pop.
pub(crate) fn check_op(op: u32, t: i32, backend: i32, flags: u64, sys: bool, out: bool) -> i32 {
    let deny = match op {
        0 | 4 | 6 => WRONLY,
        1 | 2 | 5 => RDONLY,
        3 | 7 => FD_ACCESS,
        _ => return -EINVAL as i32,
    };
    return_if!(sys && flags & deny != 0, -EPERM as i32);
    let require_out = if out { 0 } else { -EINVAL as i32 };
    match op {
        1 | 2 if !sys && matches!(t, ARRAY_OF_MAPS | HASH_OF_MAPS) => -EINVAL as i32,
        3 if backend == STACK_TRACE => 0,
        5 | 6 if backend == BLOOM_FILTER => 0,
        5 if backend == QUEUE => 0,
        3 | 6 | 7 if backend == QUEUE => require_out,
        3 if backend == HASH && t != HASH_OF_MAPS => require_out,
        3 | 5..=7 => -ENOTSUP as i32,
        _ => 0,
    }
}
pub(crate) fn value_size(t: i32, size: u32, ncpu: u32, gpu_threads: u64) -> Result<u32, i32> {
    let (width, count) = match t {
        PERCPU_ARRAY | PERCPU_HASH | LRU_PERCPU_HASH => (stride(size) as u64, u64::from(ncpu)),
        PERGPUTD_ARRAY_MAP | PERGPUTD_ARRAY_HOST_MAP => (u64::from(size), gpu_threads),
        _ => return Ok(size),
    };
    width
        .checked_mul(count)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or(-EINVAL as i32)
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
        assert_eq!(check_op(op, ty, backend, flags, sys, out), -error as i32);
    }
    assert_eq!(value_size(PERCPU_ARRAY, 5, 4, 0), Ok(32));
    assert_eq!(value_size(1502, 8, 0, 16), Ok(128));
    assert_eq!(
        value_size(PERCPU_ARRAY, u32::MAX, 2, 0),
        Err(-EINVAL as i32)
    );
    assert_eq!(value_size(1502, 8, 0, u64::MAX), Err(-EINVAL as i32));
}
