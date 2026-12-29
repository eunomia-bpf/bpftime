// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::lock::{self, ShmLock};
use crate::shm::segment::mapped;
use crate::sys::platform as plat;
use crate::sys::View;
use core::cell::UnsafeCell;
use core::ffi::c_char;
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering::*};
record! { AsyncRule { is_index: bool, prog_index: i32, nth: u8, pattern: [c_char; 32] }, Default }
record! { AsyncFrame {
    ready: AtomicU8, executing: AtomicU8, tail_call_depth: u8, has_cookie: u8,
    target_prog_fd: i32, target_ticket: u64, pid: i32, tid: i32,
    ctx_len: u32, stack_len: u32, comm: [c_char; 16], fsbase: u64, stack_rsp: usize,
    ktime_ns: u64, attach_cookie: u64, func_ip: u64, ctx_buf: [u8; 320],
} }
record! { AsyncSlot { lock: ShmLock, frame: AsyncFrame } }
record! { AsyncRing {
    real_ncpu: u32, capacity: u32, mask: u32, max_stack_bytes: u32,
    rule_count: u32, rules: [AsyncRule; 16], prog_array_gen: AtomicU64, prod_seed: AtomicU32,
    enqueued: AtomicU64, consumed: AtomicU64, sync_fallbacks: AtomicU64, dead_skipped: AtomicU64,
} }
impl AsyncRing {
    pub(crate) fn size(n: usize, bytes: usize) -> usize {
        size_of::<Self>() + n * (size_of::<AsyncSlot>() + bytes)
    }
    pub(crate) fn init(&mut self, cfg: (u32, u32, u32), rules: impl Iterator<Item = AsyncRule>) {
        let (cpus, cap, stack) = cfg;
        (self.real_ncpu, self.capacity, self.mask) = (cpus, cap, cap - 1);
        self.max_stack_bytes = stack;
        for (dst, rule) in self.rules.iter_mut().zip(rules) {
            (*dst, self.rule_count) = (rule, self.rule_count + 1);
        }
        self.prog_array_gen.store(1, Release);
    }
}
pub fn bpftime_async_ring() -> *mut AsyncRing {
    ring().map_or(Default::default(), |view| view.offset(0).cast())
}
pub fn ring_slot(ring_ptr: *mut AsyncRing, idx: i32) -> *mut AsyncSlot {
    let hit = ring().filter(|view| view.offset(0).cast() == ring_ptr);
    hit.and_then(|view| view.slot(idx as u32))
        .map_or(Default::default(), UnsafeCell::get)
}
pub fn ring_stack(ring_ptr: *mut AsyncRing, idx: i32) -> *mut u8 {
    let view = ring().filter(|view| view.offset(0).cast() == ring_ptr);
    let view = some_or_return!(view, Default::default());
    let bytes = view.max_stack_bytes as usize;
    let ok = bytes != 0 && view.slot(idx as u32).is_some();
    return_if!(!ok, Default::default());
    view.offset(AsyncRing::size(view.capacity as usize, 0) + idx as usize * bytes)
}
pub(crate) fn async_generation() -> u64 {
    ring().map_or(0, |view| view.prog_array_gen.load(Acquire))
}
pub(crate) fn bump_generation() {
    let _ = ring().map_or(0, |view| view.prog_array_gen.fetch_add(1, AcqRel));
}
pub(crate) fn vcpu_slot_count() -> i32 {
    let seg = some_or_return!(mapped(), 0);
    seg.cpus.load(Relaxed) as i32 + seg.queue.as_ref().map_or(0, |view| view.capacity as i32)
}
pub(crate) fn ring() -> Option<&'static View<'static, AsyncRing>> {
    // Both creation and attach establish the full slot and stack extents.
    mapped()?.queue.as_ref()
}
pub fn my_sched_getcpu() -> i32 {
    let state = some_or_return!(plat::tls(), -1);
    match state.cpu.get() {
        cpu @ 0.. => return cpu,
        plat::LEASE_EXHAUSTED => return -1,
        plat::LAZY_UNSET => (),
        _ => return plat::current_cpu(state),
    }
    let cpu = plat::current_cpu(state);
    if vcpu_slot_count() == 0 {
        state.cpu.set(cpu.max(plat::LAZY_UNSET));
        return cpu;
    }
    let async_hit = state.prefer_async.get() && state.claim(plat::LEASE_EXHAUSTED) >= 0;
    return_if!(async_hit, state.cpu.get());
    state.reserve();
    let vcpu = mapped().map_or(-1, |hdr| lock::try_lease_slot(hdr.vcpus(), cpu));
    (vcpu >= 0).then(|| (state.leased.set(true), state.cpu.set(vcpu)));
    vcpu.max(-1)
}
pub fn bpftime_vcpu_slot_count() -> i32 {
    let slots = vcpu_slot_count();
    return_if!(slots != 0, slots);
    plat::bpftime_possible_cpus()
}
impl plat::Tls {
    // Prefer vacant slots. Only a locked slot marked executing by a dead
    // collector may be reclaimed on the second pass. Queued work stays live.
    pub(crate) fn claim(&self, fallback: i32) -> i32 {
        self.reserve();
        let found = ring().and_then(|view| {
            let hint = &self.hint;
            (hint.get() == 0)
                .then(|| hint.set(view.prod_seed.fetch_add(1, Relaxed).wrapping_add(1)));
            let start = hint.replace(hint.get().wrapping_add(1));
            super::ring::scan(start as usize, view.capacity as usize).find_map(|(pos, reclaim)| {
                let (lock, ready, exec) = view.flags(pos as u32)?;
                let free = || ready.load(Acquire) == 0 || reclaim && exec.load(Relaxed) != 0;
                core::mem::forget(free().then(|| lock.take_if(free)).flatten()?);
                if ready.load(Acquire) != 0 {
                    exec.store(0, Relaxed);
                    ready.store(0, Release);
                    view.dead_skipped.fetch_add(1, Relaxed);
                }
                Some((pos as i32, view.real_ncpu.wrapping_add(pos as u32) as i32))
            })
        });
        let (slot_idx, cpu) = found.unwrap_or((-1, fallback));
        self.slot.set(slot_idx);
        self.cpu.set(cpu);
        slot_idx
    }
    pub fn leave(&self) {
        super::ring::leave(self);
    }
}
