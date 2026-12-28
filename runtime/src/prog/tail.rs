// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use crate::{map::array, sys::platform, *};
use core::ptr::{copy_nonoverlapping, NonNull};
use core::sync::atomic::Ordering::*;

#[cfg(target_os = "linux")]
const SP_INDEX: usize = if cfg!(target_arch = "x86_64") { 19 } else { 31 };

// Stashed on rs_exec's frame so userspace tail calls unwind before dispatching.
#[derive(Default)]
pub(crate) struct Pending {
    pub target: Option<Result<NonNull<ProgState>, i32>>,
    pub index: Option<i32>,
    pub ctx_off: Option<usize>,
    pub ret: Option<u64>,
    pub scratch: [[u8; 8]; 8],
}

/// # Safety
/// Supply the head of a live, exclusively owned program cache.
pub(crate) unsafe fn drop_targets(mut node: Option<NonNull<ProgState>>) {
    while let Some(cur) = node {
        let prog = unsafe { cur.as_ref() };
        node = NonNull::new(prog.next.cast_mut().cast());
        unsafe { destroy_program(prog.owner) };
    }
}

fn dispatch(ctx: u64, map: i32, idx: i32, copy: impl FnOnce(&mut [[u8; 8]; 8], usize)) -> i64 {
    let fd = map::with_slab(map, |slab| {
        (slab.plan.ty == PROG_ARRAY).then(|| array::prog_fd_at(&slab, idx as u32))?
    });
    let fd = some_or_return!(fd.flatten(), -1);
    let (user, cpu) = (is_program(fd), some_or_return!(platform::tls(), -1));
    let state = some_or_return!(unsafe { tls().as_ref() }, -1);
    return_if!(user && state.depth >= 128, -1);
    let (base, len, _) = cpu.entry.get();
    // A userspace target shares large register contexts (including writes).
    // Kernel targets and short aliases use a zero-padded 64-byte copy. Outside
    // the entry region, the verifier must ensure a replacement BPF stack
    // context has 64 readable bytes: r1 carries no size (#699).
    let off = ctx.wrapping_sub(base) as usize;
    let rem = len.saturating_sub(off);
    let alias_off = (user && ctx != 0 && rem > 64).then_some(off);
    let mut scratch = [[0u8; 8]; 8];
    if alias_off.is_none() && ctx != 0 {
        copy(&mut scratch, if rem == 0 { 64 } else { rem.min(64) });
    }
    let addr = some_or_return!(cpu.tail.get(), -1) as usize;
    let slot = core::ptr::with_exposed_provenance_mut::<Pending>(addr);
    let pending = some_or_return!(unsafe { slot.as_mut() }, -1);
    if !user {
        let res = backend(false).map_or(Err(-1), |imp| imp.run_prog(fd, scratch.as_flattened()));
        #[cfg(target_os = "linux")]
        sys::shm::close(fd);
        pending.ret = res.ok();
        return if pending.ret.is_some() { 0 } else { -1 };
    }
    // Nested calls share the thread state. Keep only the program borrowed.
    let cache = state.cache;
    let head = unsafe { cache.as_ref() }.and_then(|p| unsafe { p.cast::<ProgState>().as_ref() });
    let next_of = |cur: &&ProgState| unsafe { cur.next.cast::<ProgState>().as_ref() };
    let cached = core::iter::successors(head, next_of)
        .find(|cur| cur.fd == fd && cur.ticket == fd_ticket(fd));
    let mut target = cached.map(NonNull::from).ok_or(fd);
    if target.is_err() && (!cache.is_null() || attached_program(fd, |_| ()).is_none()) {
        return_if!(sys::task::active(), -1);
        let next = some_or_return!(unsafe { create_program(fd).as_mut() }, -1);
        if let Some(slot_head) = unsafe { cache.as_mut() } {
            next.next = core::mem::replace(slot_head, next.owner.cast_mut().cast());
        }
        target = Ok(NonNull::from(next));
    }
    (pending.target, pending.index) = (Some(target), Some(idx));
    (pending.ctx_off, pending.scratch) = (alias_off, scratch);
    0
}

/// # Safety
/// Only a test-run scope retains newly loaded targets, never a host callback.
/// `ctx` must be null or readable for the entry slice (or 64 bytes outside it).
pub(crate) unsafe fn run(ctx: u64, map: i32, index: i32) -> i64 {
    dispatch(ctx, map, index, |scratch, len| {
        let src = core::ptr::with_exposed_provenance(ctx as usize);
        unsafe { copy_nonoverlapping(src, scratch.as_flattened_mut().as_mut_ptr(), len) };
    })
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
    let mut slot_idx = cpu.slot.get();
    if slot_idx < 0 && cpu.cpu.get() == platform::LAZY_UNSET {
        slot_idx = cpu.claim(platform::LAZY_UNSET);
    }
    // Hold one validated ring view throughout the reservation. The lease
    // and empty slot give this producer the payload; keep the frame raw
    // because other threads can still read its atomic flags.
    let slot = ring.slot(slot_idx as u32).zip(ring.flags(slot_idx as u32));
    let slot = slot.filter(|(_, (_, ready, _))| ready.load(Acquire) == 0);
    if let Some((slot, (_, ready, executing))) = slot {
        let (id, cookie, fsbase) = (local_identity(), callback(false), sys::task::tp());
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let (mut stack_rsp, mut stack_len) = (0, 0);
        #[cfg(target_os = "linux")]
        if let Some(word) = (flags & 8 != 0 && ring.max_stack_bytes != 0)
            .then(|| ctx.get(SP_INDEX * 8..SP_INDEX * 8 + size_of::<usize>()))
            .flatten()
        {
            // The saved SP fits in ctx. Only the kernel reads the user stack.
            stack_rsp = usize::from_ne_bytes(word.try_into().unwrap_or_default());
            let (max, cache) = (
                ring.max_stack_bytes as usize,
                PROCESS.fork_ready.load(Relaxed),
            );
            let len = unsafe { thread.as_mut() }.map_or(0, |st| {
                st.stack.bytes(stack_rsp, fsbase as usize, max, cache)
            });
            let dst = ring_stack(ring.offset(0).cast(), slot_idx) as usize;
            if len > 0 && unsafe { sys::os::probe_copy(0, dst, stack_rsp, len, false) } == 0 {
                stack_len = len as u32;
            }
        }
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
        (p.ticket != fd_ticket(p.fd)).then(|| ready.store(0, Release));
        ring.enqueued.fetch_add(1, Relaxed);
    } else {
        ring.sync_fallbacks.fetch_add(1, Relaxed);
    }
    if let Some(st) = unsafe { thread.as_mut() } {
        st.pushing = false;
    }
    slot.is_some()
}
