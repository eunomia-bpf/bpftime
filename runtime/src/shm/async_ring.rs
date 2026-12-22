// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::{lock, AsyncFrame, AsyncRule, ShmLock};
use crate::shm::segment::{with_mapped, Header};
use crate::sys::shm::with_ring;
pub(crate) use crate::sys::shm::{release_vcpu, ring_unlock};
use core::ptr::null_mut;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};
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
impl AsyncRing {
    pub(crate) fn size(n: usize, bytes: usize) -> usize {
        size_of::<Self>() + n * (size_of::<AsyncSlot>() + bytes)
    }
    pub(crate) fn init(&mut self, h: &Header, n: u32, rules: impl Iterator<Item = AsyncRule>) {
        self.real_ncpu = h.cpus;
        self.capacity = n;
        self.mask = n - 1;
        self.max_stack_bytes = h.config.async_tail_call_stack_size;
        for (dst, rule) in self.rules.iter_mut().zip(rules) {
            *dst = rule;
            self.rule_count += 1;
        }
        self.prog_array_gen.store(1, Release);
    }
}
pub fn bpftime_async_ring() -> *mut AsyncRing {
    with_mapped(null_mut(), |h| {
        return_if!(h.ring == 0, null_mut());
        h.offset(h.ring).cast()
    })
}
pub fn ring_slot(p: *mut AsyncRing, i: i32) -> *mut AsyncSlot {
    with_ring(null_mut(), |r| {
        return_if!(p != r.offset(0).cast(), null_mut());
        r.slot(i as u32).unwrap_or_default()
    })
}
pub fn ring_stack(p: *mut AsyncRing, i: i32) -> *mut u8 {
    with_ring(null_mut(), |r| {
        let bytes = r.max_stack_bytes as usize;
        return_if!(p != r.offset(0).cast() || bytes == 0, null_mut());
        return_if!(i as u32 >= r.capacity, null_mut());
        r.offset(AsyncRing::size(r.capacity as usize, 0) + i as usize * bytes)
    })
}
pub(crate) fn async_generation() -> u64 {
    with_ring(0, |r| r.prog_array_gen.load(Acquire))
}
pub(crate) fn bump_generation() {
    with_ring(0, |r| r.prog_array_gen.fetch_add(1, AcqRel));
}
pub(crate) fn vcpu_slot_count() -> i32 {
    with_mapped(0, |h| h.cpus as i32 + with_ring(0, |r| r.capacity as i32))
}
pub(crate) fn try_lease_vcpu(cpu: i32) -> i32 {
    with_mapped(-1, |h| lock::try_lease_slot(h.vcpus(), cpu))
}
