// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use crate::{map::Key, sys::platform, *};
use core::{ptr::copy_nonoverlapping, sync::atomic::Ordering::*};

#[cfg(target_os = "linux")]
const SP_INDEX: usize = if cfg!(target_arch = "x86_64") { 19 } else { 31 };

// Stashed on rs_exec's frame so userspace tail calls unwind before dispatching.
#[derive(Default)]
pub(crate) struct Pending {
    pub target: Option<Result<*mut ProgState, i32>>,
    pub index: Option<i32>,
    pub ctx: Option<Ptr>,
    pub len: usize,
    pub ret: Option<u64>,
    pub scratch: [u64; 8],
}

/// # Safety
/// Supply the head of a live, exclusively owned program cache.
pub unsafe fn drop_targets(mut p: *const ProgState) {
    while let Some(prog) = unsafe { p.as_ref() } {
        p = prog.next.cast();
        unsafe { destroy_program(prog.owner) };
    }
}

/// # Safety
/// Only a test-run scope retains newly loaded targets, never a host callback.
/// `ctx` must be null or readable for the entry slice (or 64 bytes outside it).
pub(crate) unsafe fn run(ctx: u64, map: i32, index: i32) -> i64 {
    run_tail(ctx, map, index)
}

fn run_tail(ctx: u64, map: i32, index: i32) -> i64 {
    let slab = some_or_return!(unsafe { map_slab(map) }, -1);
    return_if!(slab.plan.ty != PROG_ARRAY, -1);
    let entry = unsafe { slab.lookup(map, (&raw const index).cast(), -1, &mut 0) };
    return_if!(entry.is_null(), -1);
    let fd = unsafe { sys::read_key(entry) as i32 };
    let (user, cpu) = (is_program(fd), some_or_return!(platform::tls(), -1));
    let (depth, cache) = some_or_return!(unsafe { tls().as_ref() }.map(|t| (t.depth, t.cache)), -1);
    return_if!(user && depth >= 128, -1);
    let slot = some_or_return!(cpu.tail.get(), -1);
    let (base, len, _) = cpu.entry.get();
    // A userspace target shares large register contexts (including writes).
    // Kernel targets and short aliases use a zero-padded 64-byte copy. Outside
    // the entry region, the verifier must ensure a replacement BPF stack
    // context has 64 readable bytes: r1 carries no size (#699).
    let remaining = len.saturating_sub(ctx.wrapping_sub(base) as usize);
    let mut scratch = [0u64; 8];
    let (size, dst) = (size_of_val(&scratch), scratch.as_mut_ptr().cast());
    let alias = user && ctx != 0 && remaining > size;
    if !alias && ctx != 0 {
        let n = remaining.min(size);
        unsafe { copy_nonoverlapping(ctx as Key, dst, if n == 0 { size } else { n }) };
    }
    let pending = some_or_return!(unsafe { (slot as *mut Pending).as_mut() }, -1);
    if !user {
        let mut ret = 0;
        let rc = kernel().map_or(-1, |k| unsafe { (k.run)(fd, dst.cast(), size, &mut ret) });
        #[cfg(target_os = "linux")]
        sys::shm::close(fd);
        return_if!(rc < 0, -1);
        return (pending.ret = Some(ret), 0).1;
    }
    // Nested calls share the thread state. Keep only the program borrowed.
    let head = unsafe { cache.as_ref().and_then(|h| h.cast::<ProgState>().as_ref()) };
    let cached = core::iter::successors(head, |p| unsafe { p.next.cast::<ProgState>().as_ref() })
        .find(|p| p.fd == fd && p.ticket == fd_ticket(fd));
    let mut target = cached.map(|p| core::ptr::from_ref(p).cast_mut()).ok_or(fd);
    if target.is_err() && (!cache.is_null() || attached_program(fd, |_| ()).is_none()) {
        return_if!(sys::task::active(), -1);
        let next = some_or_return!(unsafe { create_program(fd).as_mut() }, -1);
        if let Some(head) = unsafe { cache.as_mut() } {
            next.next = core::mem::replace(head, next.owner.cast_mut().cast());
        }
        target = Ok(next);
    }
    let next_len = if alias { remaining } else { size };
    (pending.target, pending.index) = (Some(target), Some(index));
    (pending.ctx, pending.len, pending.scratch) = (alias.then_some(ctx as Ptr), next_len, scratch);
    0
}

/// Enqueue a validated context slice onto the async tail-call ring.
/// Caller slices keep context and program name bounds safe outside `unsafe`.
pub(crate) fn offload(p: &ProgState, name: &[u8], ctx: &[u8], idx: Option<i32>, flags: u8) -> bool {
    return_if!(!sys::task::SUPPORTED || flags & 4 == 0, false);
    return_if!(p.fd < 0 || ctx.len() > 320, false);
    let (cpu, thread) = (some_or_return!(platform::tls(), false), tls());
    // Replay owns the original sample and stack until the nested chain returns.
    let state = some_or_return!(unsafe { thread.as_ref() }, false);
    return_if!(!state.sample.is_null() || state.pushing, false);
    let depth = state.depth;
    let ring = some_or_return!(sys::shm::ring(), false);
    if let Some(idx) = idx {
        let rules = ring.rules.iter().take(ring.rule_count as usize);
        // Count every matching rule, even after a previous rule fired.
        let mut triggered = false;
        for (rule, counter) in rules.zip(cpu.hits.as_array_of_cells()) {
            if rule.matches(name, idx) {
                counter.set(counter.get().saturating_add(1));
                triggered |= counter.get() >= rule.nth;
            }
        }
        return_if!(!triggered, false);
    }
    some_or_return!(unsafe { thread.as_mut() }, false).pushing = true;
    let mut i = cpu.slot.get();
    if i < 0 && cpu.cpu.get() == platform::LAZY_UNSET {
        i = cpu.claim(platform::LAZY_UNSET);
    }
    // Hold one validated ring view throughout the reservation. The lease
    // and empty slot give this producer the payload; keep the frame raw
    // because other threads can still read its atomic flags.
    let slot = ring
        .slot(i as u32)
        .zip(ring.flags(i as u32))
        .filter(|(_, (_, ready, _))| ready.load(Acquire) == 0);
    if let Some((slot, (_, ready, executing))) = slot {
        let (id, cookie, fsbase) = (local_identity(), callback(false), sys::task::tp());
        #[cfg(target_os = "linux")]
        let (stack_rsp, stack_len) = (flags & 8 != 0 && ring.max_stack_bytes != 0)
            .then(|| ctx.get(SP_INDEX * 8..SP_INDEX * 8 + size_of::<usize>()))
            .flatten()
            .map_or((0, 0), |word| {
                // The saved SP fits in ctx. Only the kernel reads the user stack.
                let rsp = usize::from_ne_bytes(word.try_into().unwrap_or_default());
                let max = ring.max_stack_bytes as usize;
                let cache = PROCESS.fork_ready.load(Relaxed);
                let len = unsafe { thread.as_mut() }
                    .map_or(0, |t| t.stack.bytes(rsp, fsbase as usize, max, cache));
                let dst = ring_stack(ring.offset(0).cast(), i) as usize;
                let ok = len > 0 && unsafe { sys::os::probe_copy(0, dst, rsp, len, false) } == 0;
                (rsp, if ok { len as u32 } else { 0 })
            });
        #[cfg(not(target_os = "linux"))]
        let (stack_rsp, stack_len) = (0, 0);
        let s = unsafe { &raw mut (*slot).frame };
        let (ktime, func_ip) = (clock(sys::os::MONOTONIC), callback(true).unwrap_or(0));
        let depth = if idx.is_some() { depth as u8 } else { 0 };
        unsafe {
            copy_nonoverlapping(ctx.as_ptr(), (*s).ctx_buf.as_mut_ptr(), ctx.len());
            ((*s).ctx_len, (*s).tail_call_depth) = (ctx.len() as u32, depth);
            ((*s).target_prog_fd, (*s).target_ticket) = (p.fd, p.ticket);
            ((*s).pid, (*s).tid) = ((id >> 32) as i32, id as i32);
            ((*s).ktime_ns, (*s).func_ip, (*s).fsbase) = (ktime, func_ip, fsbase);
            comm((*s).comm.as_mut_ptr(), 16);
            ((*s).attach_cookie, (*s).has_cookie) = (cookie.unwrap_or(0), cookie.is_some() as u8);
            ((*s).stack_len, (*s).stack_rsp) = (stack_len, stack_rsp);
        }
        executing.store(0, Relaxed);
        ready.swap(1, AcqRel);
        // Still holding the lease. Either reset cleared ready or our swap
        // acquired its invalidation and we must discard this old target.
        if p.ticket != fd_ticket(p.fd) {
            ready.store(0, Release);
        }
        ring.enqueued.fetch_add(1, Relaxed);
    } else {
        ring.sync_fallbacks.fetch_add(1, Relaxed);
    }
    if let Some(state) = unsafe { thread.as_mut() } {
        state.pushing = false;
    }
    slot.is_some()
}
