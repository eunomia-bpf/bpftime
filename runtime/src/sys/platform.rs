/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
//! Static host TLS. Cells allow nested execution without holding exclusive borrows.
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
    #[cfg(target_os = "linux")]
    fn sched_getcpu() -> i32;
    #[cfg(target_os = "macos")]
    fn pthread_cpu_number_np(cpu: *mut usize) -> i32;
    fn sysconf(name: i32) -> isize;
    fn bpftime_host_tls() -> *mut c_void;
    fn bpftime_host_vcpu_slot_count() -> i32;
    fn bpftime_host_try_lease_vcpu(cpu: i32) -> i32;
    fn bpftime_host_release_vcpu(vcpu: i32);
    fn bpftime_host_slots() -> crate::ffi::AsyncSlots;
    fn bpftime_host_ring_unlock(slot: i32);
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
    init: Cell<bool>,
    pub entry: Cell<(u64, usize, *const c_void)>,
    pub tail: Cell<(bool, u64)>,
}
const _: () = assert!(size_of::<Tls>() <= 80 && align_of::<Tls>() <= 16);
#[inline]
pub(crate) fn tls() -> &'static Tls {
    // The host supplies aligned zeroed storage valid for the current thread.
    let t = unsafe { &*bpftime_host_tls().cast::<Tls>() };
    if !t.init.get() {
        t.cpu.set(OUTSIDE_EXEC);
        t.real.set(LAZY_UNSET);
        t.slot.set(-1);
        t.init.set(true);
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
    let cpu = unsafe { sched_getcpu() };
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
    if unsafe { bpftime_host_vcpu_slot_count() } == 0 {
        if cpu >= 0 {
            t.cpu.set(cpu);
        }
        return cpu;
    }
    if t.prefer_async.get() && t.claim(LEASE_EXHAUSTED) >= 0 {
        return t.cpu.get();
    }
    t.reserve();
    let v = unsafe { bpftime_host_try_lease_vcpu(cpu) };
    if v >= 0 {
        t.leased.set(true);
        t.cpu.set(v);
    }
    v.max(-1)
}
pub(crate) fn bpftime_vcpu_slot_count() -> i32 {
    match unsafe { bpftime_host_vcpu_slot_count() } {
        0 => bpftime_possible_cpus(),
        s => s,
    }
}
impl Tls {
    fn reserve(&self) {
        // Publish exhaustion before a nested signal can try a second lease.
        self.cpu.set(LEASE_EXHAUSTED);
        compiler_fence(Ordering::SeqCst);
    }
    pub fn claim(&self, fallback: i32) -> i32 {
        self.reserve();
        let slots = unsafe { bpftime_host_slots() };
        let i = unsafe { crate::shm::segment::claim(&slots, &self.hint) };
        self.slot.set(i);
        let cpu = slots.base.wrapping_add(i);
        self.cpu.set(if i < 0 { fallback } else { cpu });
        i
    }
    pub fn enter(&self, prefer: bool) -> bool {
        if self.cpu.get() != OUTSIDE_EXEC {
            return false;
        }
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
            unsafe { bpftime_host_ring_unlock(i) }
            self.slot.set(-1);
        }
        if self.leased.get() {
            unsafe { bpftime_host_release_vcpu(self.cpu.get()) }
            self.leased.set(false);
        }
        self.prefer_async.set(false);
        self.real.set(LAZY_UNSET);
        self.cpu.set(OUTSIDE_EXEC);
    }
}
