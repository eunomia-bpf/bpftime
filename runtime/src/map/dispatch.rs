// SPDX-License-Identifier: MIT
//! Resolve Linux map types to their backing storage before touching SHM.
#![forbid(unsafe_code)]
use super::{array::stride, hash, lpm_trie};
use crate::ffi::MapPlan;
use crate::sys::{platform, E2BIG, EINVAL};

const HASH: i32 = 1;
const ARRAY: i32 = 2;
const PROG_ARRAY: i32 = 3;
const PERF_EVENT_ARRAY: i32 = 4;
const PERCPU_HASH: i32 = 5;
const PERCPU_ARRAY: i32 = 6;
const STACK_TRACE: i32 = 7;
const LRU_HASH: i32 = 9;
const LRU_PERCPU_HASH: i32 = 10;
const LPM_TRIE: i32 = 11;
const ARRAY_OF_MAPS: i32 = 12;
const HASH_OF_MAPS: i32 = 13;
const QUEUE: i32 = 22;
const STACK: i32 = 23;
const RINGBUF: i32 = 27;
const BLOOM_FILTER: i32 = 30;

const NO_PREALLOC: u64 = 1;
const NO_COMMON_LRU: u64 = 2;
const NUMA: u64 = 4;
const FD_ACCESS: u64 = 8 | 16;
const ZERO_SEED: u64 = 64;
const PROG_ACCESS: u64 = 128 | 256;

pub(crate) fn plan(
    t: i32,
    key: u32,
    size: u32,
    n: u32,
    flags: u64,
    extra: u64,
    page: usize,
) -> MapPlan {
    let (ncpu, slots) = match t {
        PERCPU_ARRAY | PERCPU_HASH | LRU_PERCPU_HASH => (
            platform::bpftime_possible_cpus() as u32,
            platform::bpftime_vcpu_slot_count() as u32,
        ),
        _ => (0, 0),
    };
    let mut plan = MapPlan {
        backend: t,
        ncpu,
        slots,
        lru: matches!(t, LRU_HASH | LRU_PERCPU_HASH),
        array_kind: 0,
        hashes: 0,
    };
    let invalid = -EINVAL as i32;
    let bad_access = |allowed: u64| {
        flags & !(NUMA | FD_ACCESS | PROG_ACCESS | allowed) != 0
            || flags & FD_ACCESS == FD_ACCESS
            || flags & PROG_ACCESS == PROG_ACCESS
    };
    let empty = size == 0 || n == 0;
    plan.backend = match t {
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
        LRU_PERCPU_HASH if flags & NO_COMMON_LRU != 0 => {
            -if cfg!(target_os = "macos") { 45 } else { 95 }
        }
        LRU_PERCPU_HASH if empty || key == 0 || flags & NUMA != 0 => invalid,
        LRU_PERCPU_HASH => {
            let width = stride(size);
            let limit = 32768usize.checked_next_multiple_of(page).unwrap_or(0);
            if width > limit
                || hash::bpftime_rs_hash_required_size(
                    n as usize,
                    key as usize,
                    width * ncpu as usize,
                    1,
                ) == 0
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
        BLOOM_FILTER if extra > 15 => invalid,
        BLOOM_FILTER => {
            plan.hashes = if extra == 0 { 5 } else { extra as u8 };
            BLOOM_FILTER
        }
        RINGBUF if !n.is_power_of_two() => invalid,
        STACK_TRACE if key != 4 || size % 8 != 0 || n == 0 => invalid,
        LPM_TRIE if lpm_trie::bpftime_runtime_rs_lpm_required_bytes(key, size, n) == 0 => invalid,
        _ => t,
    };
    plan
}
