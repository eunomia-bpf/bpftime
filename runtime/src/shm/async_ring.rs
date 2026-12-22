// SPDX-License-Identifier: MIT
use super::*;
use segment::{base, with_mapped};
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
pub(crate) unsafe fn init_async(cfg: &RuntimeConfig, ncpu: u32) -> Option<usize> {
    let spec = cfg.async_tail_call_rules.as_ptr();
    let mut rules = async_rules(name_bytes(spec)).peekable();
    return_if!(rules.peek().is_none(), Some(0));
    let n = 1usize << cfg.async_tail_call_queue_size.clamp(16, 512).ilog2();
    let bytes = cfg.async_tail_call_stack_size as usize;
    let size = size_of::<AsyncRing>() + n * (size_of::<AsyncSlot>() + bytes);
    let p = segment::allocate(size, 8)?.cast::<AsyncRing>();
    let r = &mut *p;
    r.real_ncpu = ncpu;
    r.capacity = n as u32;
    r.mask = r.capacity - 1;
    r.max_stack_bytes = bytes as u32;
    r.rule_count = 0;
    for (dst, rule) in r.rules.iter_mut().zip(rules) {
        *dst = rule;
        r.rule_count += 1;
    }
    r.prog_array_gen.store(1, Release);
    let slots = p.add(1).cast::<AsyncSlot>();
    for i in 0..n {
        return_if!(!(*slots.add(i)).lock.init(), None);
    }
    Some(p as usize - base() as usize)
}
#[forbid(unsafe_code)]
pub fn bpftime_async_ring() -> *mut AsyncRing {
    with_mapped(null_mut(), |base, h| {
        return_if!(h.ring == 0, null_mut());
        base.wrapping_add(h.ring).cast()
    })
}
fn with_async_ring<T>(default: T, f: impl FnOnce(&AsyncRing) -> T) -> T {
    unsafe { bpftime_async_ring().as_ref() }.map_or(default, f)
}
pub unsafe fn ring_slot(p: *mut AsyncRing, i: i32) -> *mut AsyncSlot {
    return_if!(p.is_null() || i as u32 >= (*p).capacity, null_mut());
    p.add(1).cast::<AsyncSlot>().add(i as usize)
}
pub unsafe fn ring_stack(r: *mut AsyncRing, i: i32) -> *mut u8 {
    return_if!(ring_slot(r, i).is_null(), null_mut());
    let bytes = (*r).max_stack_bytes as usize;
    return_if!(bytes == 0, null_mut());
    let stacks = r.add(1).cast::<AsyncSlot>().add((*r).capacity as usize);
    stacks.cast::<u8>().add(i as usize * bytes)
}
#[forbid(unsafe_code)]
pub(crate) fn async_generation() -> u64 {
    with_async_ring(0, |r| r.prog_array_gen.load(Acquire))
}
#[forbid(unsafe_code)]
pub(crate) fn bump_generation() {
    with_async_ring(0, |r| r.prog_array_gen.fetch_add(1, AcqRel));
}
/// # Safety
/// The calling thread must hold the mutex lease for slot i and be outside a signal handler.
pub(crate) unsafe fn ring_unlock(i: i32) {
    if let Some(slot) = ring_slot(bpftime_async_ring(), i).as_ref() {
        slot.lock.release()
    }
}
#[forbid(unsafe_code)]
pub(crate) fn vcpu_slot_count() -> i32 {
    with_mapped(0, |_, h| {
        h.cpus as i32 + with_async_ring(0, |r| r.capacity as i32)
    })
}
#[forbid(unsafe_code)]
fn vcpus(h: &segment::Header) -> &[ShmLock] {
    h.vcpu.get(..h.cpus as usize).unwrap_or_default()
}
#[forbid(unsafe_code)]
pub(crate) fn try_lease_vcpu(cpu: i32) -> i32 {
    with_mapped(-1, |_, h| lock::try_lease_slot(vcpus(h), cpu))
}
/// # Safety
/// The calling thread must hold this vCPU's mutex lease and be outside a signal handler.
pub(crate) unsafe fn release_vcpu(cpu: i32) {
    with_mapped((), |_, h| {
        lock::release_slot(vcpus(h), cpu, |m| m.release())
    })
}
