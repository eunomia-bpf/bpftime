/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
//! Per-thread execution state. Cells allow nested execution without holding exclusive borrows.
use crate::ffi::*;
use core::{
    cell::Cell,
    ffi::c_void,
    sync::atomic::{compiler_fence, AtomicI32, Ordering},
};
const LEASE_EXHAUSTED: i32 = -3; // Set while a lease is being taken.
const OUTSIDE_EXEC: i32 = -2;
pub(crate) const LAZY_UNSET: i32 = -1;
const MAX_CPU_COUNT: i64 = 1024; // BPFTIME_MAX_CPU_COUNT, kept in lockstep.
pub(crate) const TC_HITS: usize = 16; // async_tail_call_ring::MAX_RULES.
#[cfg(target_os = "linux")]
const SC_NPROCESSORS_CONF: i32 = 83; // glibc.
#[cfg(target_os = "macos")]
const SC_NPROCESSORS_CONF: i32 = 57; // Darwin.
extern "C" {
    #[cfg(target_os = "macos")]
    fn pthread_cpu_number_np(cpu: *mut usize) -> i32;
    fn sysconf(name: i32) -> isize;
}
static POSSIBLE_CPUS: AtomicI32 = AtomicI32::new(0);
pub(crate) struct Tls {
    pub cpu: Cell<i32>,
    real: Cell<i32>,
    pub leased: Cell<bool>,
    prefer_async: Cell<bool>,
    pub slot: Cell<i32>,
    hint: Cell<u32>,
    pub hits: Cell<[u8; TC_HITS]>,
    pub dirty: Cell<bool>,
    initialized: Cell<bool>,
    pub entry: Cell<(u64, usize, *const c_void)>,
    pub tail: Cell<(bool, u64)>,
}
const _: () = assert!(size_of::<Tls>() <= 80 && align_of::<Tls>() <= 16);
#[inline]
pub(crate) fn tls() -> &'static Tls {
    let t = unsafe { &(*super::helpers::local()).execution };
    if !t.initialized.get() {
        t.init();
        t.initialized.set(true);
    }
    t
}
pub(crate) fn bpftime_possible_cpus() -> i32 {
    if let n @ 1.. = POSSIBLE_CPUS.load(Ordering::Relaxed) {
        return n;
    }
    let n = unsafe { sysconf(SC_NPROCESSORS_CONF) }.clamp(1, MAX_CPU_COUNT as isize) as i32;
    POSSIBLE_CPUS.store(n, Ordering::Relaxed);
    n
}
#[inline]
pub(crate) fn current_cpu(t: &Tls) -> i32 {
    if let c @ 0.. = t.real.get() {
        return c;
    }
    #[cfg(target_os = "linux")]
    let cpu = {
        let mut id = 0;
        if super::helpers::cpu(Some(&mut id), None) {
            id as i32
        } else {
            -1
        }
    };
    #[cfg(target_os = "macos")] // XNU has no sched_getcpu(); this is the SDK query.
    let cpu = {
        let mut n = 0usize;
        if unsafe { pthread_cpu_number_np(&mut n) } != 0 {
            -1
        } else {
            n as i32
        }
    };
    if t.cpu.get() != OUTSIDE_EXEC && cpu >= 0 {
        t.real.set(cpu);
    }
    cpu
}
pub(crate) fn my_sched_getcpu() -> i32 {
    let t = tls();
    match t.cpu.get() {
        cpu @ 0.. => return cpu,
        LEASE_EXHAUSTED => return -1,
        LAZY_UNSET => (),
        _ => return current_cpu(t),
    }
    let cpu = current_cpu(t);
    if unsafe { vcpu_slot_count() } == 0 {
        if cpu >= 0 {
            t.cpu.set(cpu);
        }
        return cpu;
    }
    return_if!(
        t.prefer_async.get() && t.claim(LEASE_EXHAUSTED) >= 0,
        t.cpu.get()
    );
    t.reserve();
    let v = unsafe { try_lease_vcpu(cpu) };
    if v >= 0 {
        t.leased.set(true);
        t.cpu.set(v);
    }
    v.max(-1)
}
pub(crate) fn bpftime_vcpu_slot_count() -> i32 {
    match unsafe { vcpu_slot_count() } {
        0 => bpftime_possible_cpus(),
        s => s,
    }
}
impl Tls {
    fn init(&self) {
        self.cpu.set(OUTSIDE_EXEC);
        self.real.set(LAZY_UNSET);
        self.slot.set(-1);
    }
    fn reserve(&self) {
        // Publish exhaustion before a nested signal can try a second lease.
        self.cpu.set(LEASE_EXHAUSTED);
        compiler_fence(Ordering::SeqCst);
    }
    pub fn claim(&self, fallback: i32) -> i32 {
        self.reserve();
        let r = unsafe { bpftime_async_ring() };
        let (i, cpu) = unsafe {
            if r.is_null() {
                (-1, -1)
            } else {
                let i = crate::shm::segment::claim(r, &self.hint);
                (i, ((*r).real_ncpu as i32).wrapping_add(i))
            }
        };
        self.slot.set(i);
        self.cpu.set(if i < 0 { fallback } else { cpu });
        i
    }
    pub fn enter(&self, prefer: bool) -> bool {
        return_if!(self.cpu.get() != OUTSIDE_EXEC, false);
        self.cpu.set(LAZY_UNSET);
        self.prefer_async.set(prefer);
        self.slot.set(-1);
        if self.dirty.replace(false) {
            self.hits.set([0; TC_HITS]);
        }
        true
    }
    pub fn leave(&self) {
        if let i @ 0.. = self.slot.get() {
            unsafe { ring_unlock(i) }
            self.slot.set(-1);
        }
        if self.leased.get() {
            unsafe { release_vcpu(self.cpu.get()) }
            self.leased.set(false);
        }
        self.prefer_async.set(false);
        self.init();
    }
}
