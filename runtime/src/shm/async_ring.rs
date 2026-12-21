// SPDX-License-Identifier: MIT
use super::*;
use segment::{base, header};
#[repr(C)]
pub struct AsyncSlot {
    pub(crate) lock: ShmLock,
    pub(crate) frame: AsyncFrame,
}
#[repr(C)]
pub struct AsyncRing {
    pub(crate) real_ncpu: u32,
    pub(crate) capacity: u32,
    pub(crate) mask: u32,
    pub(crate) max_stack_bytes: u32,
    pub(crate) rule_count: u32,
    pub(crate) rules: [AsyncRule; 16],
    pub(crate) prog_array_gen: AtomicU64,
    pub(crate) prod_seed: AtomicU32,
    pub(crate) enqueued: AtomicU64,
    pub(crate) consumed: AtomicU64,
    pub(crate) sync_fallbacks: AtomicU64,
    pub(crate) dead_skipped: AtomicU64,
}
pub(crate) unsafe fn init_async(offset: &mut usize, cfg: &RuntimeConfig, ncpu: u32) -> bool {
    let spec = cfg.async_tail_call_rules.as_ptr();
    if session::rules(name_bytes(spec)).next().is_none() {
        return true;
    }
    let n = 1usize << cfg.async_tail_call_queue_size.clamp(16, 512).ilog2();
    let bytes = cfg.async_tail_call_stack_size as usize;
    let Some(p) = segment::allocate(
        size_of::<AsyncRing>() + n * (size_of::<AsyncSlot>() + bytes),
        8,
    ) else {
        return false;
    };
    let r = &mut *p.cast::<AsyncRing>();
    r.real_ncpu = ncpu;
    r.capacity = n as u32;
    r.mask = r.capacity - 1;
    r.max_stack_bytes = bytes as u32;
    r.rule_count = bpftime_rs_rules(spec, r.rules.as_mut_ptr(), 16);
    r.prog_array_gen.store(1, Release);
    for i in 0..n {
        if !(*p.add(size_of::<AsyncRing>()).cast::<AsyncSlot>().add(i))
            .lock
            .init()
        {
            return false;
        }
    }
    *offset = p as usize - base() as usize;
    true
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_async_ring() -> *mut AsyncRing {
    header()
        .filter(|h| h.ring != 0)
        .map_or(null_mut(), |h| base().add(h.ring).cast())
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_async_slot(i: i32) -> *mut AsyncSlot {
    ring_slot(bpftime_async_ring(), i)
}
unsafe fn ring_slot(p: *mut AsyncRing, i: i32) -> *mut AsyncSlot {
    if p.is_null() || i as u32 >= (*p).capacity {
        return null_mut();
    }
    p.add(1).cast::<AsyncSlot>().add(i as usize)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_async_stack(i: i32) -> *mut u8 {
    ring_stack(bpftime_async_ring(), i)
}
unsafe fn ring_stack(r: *mut AsyncRing, i: i32) -> *mut u8 {
    if ring_slot(r, i).is_null() || (*r).max_stack_bytes == 0 {
        return null_mut();
    }
    r.add(1)
        .cast::<AsyncSlot>()
        .add((*r).capacity as usize)
        .cast::<u8>()
        .add(i as usize * (*r).max_stack_bytes as usize)
}
pub(crate) unsafe fn async_frame(
    i: i32,
    stack: *mut *mut u8,
    max: *mut u32,
    counts: *mut *mut AtomicU64,
) -> *mut AsyncFrame {
    let r = bpftime_async_ring();
    if r.is_null() {
        return null_mut();
    }
    *counts = &raw mut (*r).sync_fallbacks;
    *counts.add(1) = &raw mut (*r).enqueued;
    *stack = ring_stack(r, i);
    *max = (*r).max_stack_bytes;
    let s = ring_slot(r, i);
    if s.is_null() {
        return null_mut();
    }
    &raw mut (*s).frame
}
pub(crate) unsafe fn slots() -> AsyncSlots {
    let r = bpftime_async_ring();
    let p = ring_slot(r, 0);
    if p.is_null() {
        return core::mem::zeroed();
    }
    AsyncSlots {
        lock: p.cast(),
        ready: (&raw mut (*p).frame.ready).cast(),
        executing: (&raw mut (*p).frame.executing).cast(),
        seed: (&raw mut (*r).prod_seed).cast(),
        dead: (&raw mut (*r).dead_skipped).cast(),
        stride: size_of::<AsyncSlot>(),
        capacity: (*r).capacity,
        base: (*r).real_ncpu as i32,
    }
}
pub(crate) unsafe fn async_rules(n: &mut u32) -> *const AsyncRule {
    bpftime_async_ring().as_ref().map_or(null_mut(), |r| {
        *n = r.rule_count;
        r.rules.as_ptr()
    })
}
pub(crate) unsafe fn async_generation() -> u64 {
    bpftime_async_ring()
        .as_ref()
        .map_or(0, |r| r.prog_array_gen.load(Acquire))
}
pub(crate) unsafe fn bump_generation() {
    if let Some(r) = bpftime_async_ring().as_ref() {
        r.prog_array_gen.fetch_add(1, AcqRel);
    }
}
pub(crate) unsafe fn ring_unlock(i: i32) {
    if let Some(s) = bpftime_async_slot(i).as_ref() {
        s.lock.release()
    }
}
pub(crate) unsafe fn vcpu_slot_count() -> i32 {
    header().map_or(0, |h| {
        h.cpus as i32
            + bpftime_async_ring()
                .as_ref()
                .map_or(0, |r| r.capacity as i32)
    })
}
pub(crate) unsafe fn try_lease_vcpu(cpu: i32) -> i32 {
    header().map_or(-1, |h| {
        bpftime_shm_lock_try_lease_slot(h.vcpu.as_ptr(), h.cpus as i32, cpu)
    })
}
pub(crate) unsafe fn release_vcpu(cpu: i32) {
    if let Some(h) = header() {
        bpftime_shm_lock_release_slot(h.vcpu.as_ptr(), h.cpus as i32, cpu)
    }
}
