// SPDX-License-Identifier: MIT
use super::*;
use segment::{base, header};
record!(AsyncSlot {
    lock: ShmLock,
    frame: AsyncFrame
});
record!(AsyncRing {
    real_ncpu: u32,
    capacity: u32,
    mask: u32,
    max_stack_bytes: u32,
    rule_count: u32,
    rules: [AsyncRule; 16],
    prog_array_gen: AtomicU64,
    prod_seed: AtomicU32,
    enqueued: AtomicU64,
    consumed: AtomicU64,
    sync_fallbacks: AtomicU64,
    dead_skipped: AtomicU64,
});
pub(crate) unsafe fn init_async(offset: &mut usize, cfg: &RuntimeConfig, ncpu: u32) -> bool {
    let spec = cfg.async_tail_call_rules.as_ptr();
    return_if!(session::rules(name_bytes(spec)).next().is_none(), true);
    let n = 1usize << cfg.async_tail_call_queue_size.clamp(16, 512).ilog2();
    let bytes = cfg.async_tail_call_stack_size as usize;
    let p = some_or_return!(
        segment::allocate(
            size_of::<AsyncRing>() + n * (size_of::<AsyncSlot>() + bytes),
            8
        ),
        false
    );
    let r = &mut *p.cast::<AsyncRing>();
    r.real_ncpu = ncpu;
    r.capacity = n as u32;
    r.mask = r.capacity - 1;
    r.max_stack_bytes = bytes as u32;
    r.rule_count = bpftime_rs_rules(spec, r.rules.as_mut_ptr(), 16);
    r.prog_array_gen.store(1, Release);
    for i in 0..n {
        return_if!(
            !(*p.add(size_of::<AsyncRing>()).cast::<AsyncSlot>().add(i))
                .lock
                .init(),
            false
        );
    }
    *offset = p as usize - base() as usize;
    true
}
export!(unsafe fn bpftime_async_ring() -> *mut AsyncRing =>
    header() .filter(|h| h.ring != 0) .map_or(null_mut(), |h| base().add(h.ring).cast()));
export!(unsafe fn bpftime_async_slot(i: i32) -> *mut AsyncSlot => ring_slot(bpftime_async_ring(), i));
pub(crate) unsafe fn ring_slot(p: *mut AsyncRing, i: i32) -> *mut AsyncSlot {
    return_if!(p.is_null() || i as u32 >= (*p).capacity, null_mut());
    p.add(1).cast::<AsyncSlot>().add(i as usize)
}
export!(unsafe fn bpftime_async_stack(i: i32) -> *mut u8 => ring_stack(bpftime_async_ring(), i));
unsafe fn ring_stack(r: *mut AsyncRing, i: i32) -> *mut u8 {
    return_if!(
        ring_slot(r, i).is_null() || (*r).max_stack_bytes == 0,
        null_mut()
    );
    r.add(1)
        .cast::<AsyncSlot>()
        .add((*r).capacity as usize)
        .cast::<u8>()
        .add(i as usize * (*r).max_stack_bytes as usize)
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
