/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#![forbid(unsafe_code)]
//! Per-thread execution state. Cells allow nested execution without holding exclusive borrows.
use core::cell::Cell;
use core::ffi::c_void;
use core::sync::atomic::{compiler_fence, AtomicI32, Ordering};
pub(crate) const LEASE_EXHAUSTED: i32 = -3; // Set while a lease is being taken.
pub(crate) const OUTSIDE_EXEC: i32 = -2;
pub(crate) const LAZY_UNSET: i32 = -1;
const MAX_CPU_COUNT: isize = 1024; // BPFTIME_MAX_CPU_COUNT, kept in lockstep.
pub(crate) const TC_HITS: usize = 16; // async_tail_call_ring::MAX_RULES.

static POSSIBLE_CPUS: AtomicI32 = AtomicI32::new(0);
pub struct Tls {
    pub(crate) cpu: Cell<i32>,
    real: Cell<i32>,
    pub(crate) leased: Cell<bool>,
    pub(crate) prefer_async: Cell<bool>,
    pub(crate) slot: Cell<i32>,
    pub(crate) hint: Cell<u32>,
    pub(crate) hits: Cell<[u8; TC_HITS]>,
    pub(crate) tail: Cell<Option<u64>>,
    pub(crate) entry: Cell<(u64, usize, *const c_void)>,
}
const _: () = assert!(size_of::<Tls>() <= 80 && align_of::<Tls>() <= 16);
pub use super::task::execution as tls;
pub fn bpftime_possible_cpus() -> i32 {
    let cached = POSSIBLE_CPUS.load(Ordering::Relaxed);
    return_if!(cached > 0, cached);
    let count = super::os::sysconf(super::abi::SC_NPROCESSORS_CONF).clamp(1, MAX_CPU_COUNT) as i32;
    POSSIBLE_CPUS.store(count, Ordering::Relaxed);
    count
}
#[inline]
pub(crate) fn current_cpu(state: &Tls) -> i32 {
    let cached = state.real.get();
    return_if!(cached >= 0, cached);
    #[cfg(target_os = "linux")]
    let cpu = super::os::cpu().0;
    #[cfg(target_os = "macos")] // XNU has no sched_getcpu(); this is the SDK query.
    let cpu = {
        let mut num = 0usize;
        return_if!(super::os::pthread_cpu_number_np(&mut num) != 0, -1);
        num as i32
    };
    if state.cpu.get() != OUTSIDE_EXEC && cpu >= 0 {
        state.real.set(cpu);
    }
    cpu
}
impl Tls {
    pub(crate) fn init(&self) {
        self.cpu.set(OUTSIDE_EXEC);
        self.real.set(LAZY_UNSET);
        self.slot.set(-1);
    }
    pub(crate) fn reserve(&self) {
        // Publish exhaustion before a nested signal can try a second lease.
        self.cpu.set(LEASE_EXHAUSTED);
        compiler_fence(Ordering::SeqCst);
    }
    pub fn enter(&self, prefer: bool) -> bool {
        return_if!(self.cpu.get() != OUTSIDE_EXEC, false);
        self.cpu.set(LAZY_UNSET);
        self.prefer_async.set(prefer);
        // All sixteen rule counters belong to this outer execution.
        self.hits.set([0; TC_HITS]);
        true
    }
}
