/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
//! CPU/vCPU leasing from the deleted C++ platform_utils; identical ABI/invariants,
//! host SHM shims only, no alloc/heap. OUTSIDE_EXEC survives async overrides; TLS is zeroed and lazily initialized here.
use core::{
    ffi::c_void,
    sync::atomic::{compiler_fence, AtomicI32, Ordering},
};
const LEASE_EXHAUSTED: i32 = -3; // Set while a lease is being taken.
const OUTSIDE_EXEC: i32 = -2;
const LAZY_UNSET: i32 = -1;
const MAX_CPU_COUNT: i64 = 1024; // BPFTIME_MAX_CPU_COUNT, kept in lockstep.
const TC_HITS: usize = 16; // async_tail_call_ring::MAX_RULES.
const TLS_MAGIC: u32 = 0x5255_5354; // "RUST"; zero marks an uninitialized block.
#[cfg(target_os = "linux")]
const SC_NPROCESSORS_CONF: i32 = 83; // glibc.
#[cfg(target_os = "macos")]
const SC_NPROCESSORS_CONF: i32 = 57; // Darwin.
#[cfg(target_os = "linux")]
extern "C" {
    fn sched_getcpu() -> i32;
}
#[cfg(target_os = "macos")]
extern "C" {
    fn pthread_cpu_number_np(cpu: *mut usize) -> i32;
}
// Host shims (bpftime_prog.cpp): per-thread storage and raw SHM actions.
extern "C" {
    fn sysconf(name: i32) -> isize;
    fn bpftime_host_tls() -> *mut c_void;
    fn bpftime_host_has_vcpu_locks() -> i32; // False until global SHM is ready.
    fn bpftime_host_vcpu_slot_count() -> i32;
    fn bpftime_host_try_lease_vcpu(cpu: i32) -> i32;
    fn bpftime_host_release_vcpu(vcpu: i32);
    fn bpftime_host_async_ring() -> *mut c_void;
    fn bpftime_host_ring_try_claim(ring: *mut c_void, hint: *mut u32) -> i32;
    fn bpftime_host_ring_unlock(ring: *mut c_void, slot: i32);
    fn bpftime_host_ring_real_ncpu(ring: *const c_void) -> u32;
}
static POSSIBLE_CPUS: AtomicI32 = AtomicI32::new(0);
/// Per-thread state in the host's zeroed buffer; raw-pointer access only, so a signal re-entering on this thread never aliases a reference.
#[repr(C)]
struct Tls {
    bpf_cpu: i32,
    real_cpu: i32,
    leased: bool,
    prefer_async: bool,
    async_slot: i32,
    async_hint: u32,
    tc_hits: [u8; TC_HITS],
    tc_dirty: bool,
    init: u32,
}
const TLS_DEFAULT: Tls = Tls {
    bpf_cpu: OUTSIDE_EXEC,
    real_cpu: LAZY_UNSET,
    leased: false,
    prefer_async: false,
    async_slot: -1,
    async_hint: 0,
    tc_hits: [0; TC_HITS],
    tc_dirty: false,
    init: TLS_MAGIC,
};
const _: () = assert!(core::mem::size_of::<Tls>() <= 64);
#[inline]
fn tls() -> *mut Tls {
    let p = unsafe { bpftime_host_tls().cast::<Tls>() };
    if unsafe { (*p).init } != TLS_MAGIC {
        unsafe { core::ptr::write(p, TLS_DEFAULT) }
    }
    p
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
fn current_cpu(t: *mut Tls) -> i32 {
    if unsafe { (*t).real_cpu } >= 0 {
        return unsafe { (*t).real_cpu };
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
    if unsafe { (*t).bpf_cpu } != OUTSIDE_EXEC && cpu >= 0 {
        unsafe { (*t).real_cpu = cpu }
    }
    cpu
}
pub(crate) fn bpftime_get_current_cpu() -> i32 {
    current_cpu(tls())
}
// Claim an async ring slot and record it; returns the slot index or -1.
unsafe fn claim_async(t: *mut Tls) -> i32 {
    let ring = bpftime_host_async_ring();
    if ring.is_null() {
        return -1;
    }
    let mut hint = (*t).async_hint;
    let slot = bpftime_host_ring_try_claim(ring, &mut hint);
    (*t).async_hint = hint;
    if slot < 0 {
        return -1;
    }
    (*t).async_slot = slot;
    (*t).bpf_cpu = bpftime_host_ring_real_ncpu(ring) as i32 + slot;
    slot
}
pub(crate) fn my_sched_getcpu() -> i32 {
    let t = tls();
    unsafe {
        if (*t).bpf_cpu >= 0 {
            return (*t).bpf_cpu;
        }
        if (*t).bpf_cpu == LEASE_EXHAUSTED {
            return -1;
        }
        let cpu = current_cpu(t);
        if (*t).bpf_cpu != LAZY_UNSET {
            return cpu;
        }
        // No vCPU slots (no shm or older segment): per-CPU maps use one column per real CPU.
        if bpftime_host_has_vcpu_locks() == 0 {
            if cpu >= 0 {
                (*t).bpf_cpu = cpu;
            }
            return cpu;
        }
        // Exhaustion is published before the lease attempt: a nested signal exec never takes a second slot.
        (*t).bpf_cpu = LEASE_EXHAUSTED;
        compiler_fence(Ordering::SeqCst);
        if (*t).prefer_async && claim_async(t) >= 0 {
            return (*t).bpf_cpu;
        }
        let vcpu = bpftime_host_try_lease_vcpu(cpu);
        if vcpu < 0 {
            return -1;
        }
        (*t).leased = true;
        (*t).bpf_cpu = vcpu;
        vcpu
    }
}
pub(crate) fn bpftime_get_perf_output_cpu() -> i32 {
    let n = bpftime_possible_cpus();
    let t = tls();
    let b = unsafe { (*t).bpf_cpu };
    if (0..n).contains(&b) {
        return b;
    }
    match current_cpu(t) {
        c if (0..n).contains(&c) => c,
        _ => {
            if b >= 0 {
                b % n
            } else {
                0
            }
        }
    }
}
pub(crate) fn bpftime_vcpu_slot_count() -> i32 {
    if unsafe { bpftime_host_has_vcpu_locks() } == 0 {
        return bpftime_possible_cpus();
    }
    match unsafe { bpftime_host_vcpu_slot_count() } {
        0 => bpftime_possible_cpus(),
        s => s,
    }
}
pub(crate) fn bpftime_claim_or_get_async_slot() -> i32 {
    let t = tls();
    unsafe {
        if (*t).async_slot >= 0 {
            return (*t).async_slot;
        }
        // PERCPU_* state already lives on a real vCPU, never in the async scratchpad slot.
        if (*t).bpf_cpu != LAZY_UNSET {
            return -1;
        }
        (*t).bpf_cpu = LEASE_EXHAUSTED;
        compiler_fence(Ordering::SeqCst);
        let slot = claim_async(t);
        if slot < 0 {
            (*t).bpf_cpu = LAZY_UNSET;
        }
        slot
    }
}
pub(crate) fn bpftime_rs_async_tail_call_hit_slot(rule_idx: u32) -> *mut u8 {
    unsafe {
        let t = tls();
        (*t).tc_dirty = true;
        core::ptr::addr_of_mut!((*t).tc_hits)
            .cast::<u8>()
            .add((rule_idx as usize) & (TC_HITS - 1))
    }
}
pub(crate) fn bpftime_enter_bpf_exec(prefer_async_slot: bool) -> bool {
    let t = tls();
    unsafe {
        // A non-outside bpf_cpu means a nested exec or an async continuation override; keep it.
        if (*t).bpf_cpu != OUTSIDE_EXEC {
            return false;
        }
        (*t).bpf_cpu = LAZY_UNSET;
        (*t).prefer_async = prefer_async_slot;
        (*t).async_slot = -1;
        if (*t).tc_dirty {
            core::ptr::write_bytes(
                core::ptr::addr_of_mut!((*t).tc_hits).cast::<u8>(),
                0,
                TC_HITS,
            );
            (*t).tc_dirty = false;
        }
    }
    true
}
pub(crate) fn bpftime_leave_bpf_exec() {
    let t = tls();
    unsafe {
        if (*t).async_slot >= 0 {
            let ring = bpftime_host_async_ring();
            if !ring.is_null() {
                bpftime_host_ring_unlock(ring, (*t).async_slot);
            }
            (*t).async_slot = -1;
        }
        if (*t).leased {
            bpftime_host_release_vcpu((*t).bpf_cpu);
            (*t).leased = false;
        }
        (*t).prefer_async = false;
        (*t).real_cpu = LAZY_UNSET;
        (*t).bpf_cpu = OUTSIDE_EXEC;
    }
}
pub(crate) fn bpftime_vcpu_override_enter(vcpu: i32, prev_cpu: *mut i32, prev_leased: *mut bool) {
    let t = tls();
    unsafe {
        if !prev_cpu.is_null() {
            *prev_cpu = (*t).bpf_cpu;
        }
        if !prev_leased.is_null() {
            *prev_leased = (*t).leased;
        }
        if vcpu >= 0 {
            (*t).bpf_cpu = vcpu;
            (*t).leased = false;
        }
    }
}
pub(crate) fn bpftime_vcpu_override_leave(prev_cpu: i32, prev_leased: bool) {
    unsafe {
        let t = tls();
        (*t).bpf_cpu = prev_cpu;
        (*t).leased = prev_leased;
    }
}
