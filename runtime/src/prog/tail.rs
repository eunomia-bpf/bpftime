// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::vm::{resolve_tail, with_pending};
use crate::{map::array, sys::platform, *};
use core::sync::atomic::Ordering::*;
use core::{cell::Cell, ptr::NonNull};

#[cfg(target_os = "linux")]
const SP_INDEX: usize = if cfg!(target_arch = "x86_64") { 19 } else { 31 };

// Stashed on rs_exec's frame so userspace tail calls unwind before dispatching.
#[derive(Default)]
pub(crate) struct Pending {
    pub target: Cell<Option<Result<NonNull<ProgState>, i32>>>,
    pub index: Cell<Option<i32>>,
    pub ctx_off: Cell<Option<usize>>,
    pub ret: Cell<Option<u64>>,
    pub scratch: Cell<[[u8; 8]; 8]>,
}

/// Execute a BPF tail call by copying short/kernel contexts via caller-provided `copy`.
/// Keeps `tail.rs` free of `unsafe` while preserving the fast in-process copy path.
pub(crate) fn run(ctx: u64, map: i32, index: i32, copy: impl FnOnce(&mut [u8])) -> i64 {
    let fd = map::with_slab(map, |slab| {
        let slots = (index >= 0).then(|| slab.descriptors(PROG_ARRAY))??;
        array::decode_prog(slots.get(index as usize)?.load(Acquire))
    });
    let fd = some_or_return!(fd.flatten(), -1);
    let (user, cpu) = (is_program(fd), some_or_return!(platform::tls(), -1));
    let state = some_or_return!(sys::task::thread_state(), -1);
    return_if!(user && state.depth.get() >= 128, -1);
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
        let bytes = if rem == 0 { 64 } else { rem.min(64) };
        copy(&mut scratch.as_flattened_mut()[..bytes]);
    }
    with_pending(|pending| {
        if !user {
            let flat = scratch.as_flattened();
            let res = backend(false).map_or(Err(-1), |imp| imp.run_prog(fd, flat));
            #[cfg(target_os = "linux")]
            sys::shm::close(fd);
            pending.ret.set(res.ok());
            return if res.is_ok() { 0 } else { -1 };
        }
        let target = some_or_return!(resolve_tail(fd), -1);
        pending.target.set(Some(target));
        pending.index.set(Some(index));
        pending.ctx_off.set(alias_off);
        pending.scratch.set(scratch);
        0
    })
    .unwrap_or(-1)
}

// Safe async tail-call submission; raw ring slot projection stays inside `sys::shm`.
// Keep `tail.rs` completely `#![forbid(unsafe_code)]` while preserving all ABI invariants.
/// Enqueue a validated context slice onto the async tail-call ring.
/// Caller slices keep context and program name bounds safe outside `unsafe`.
pub(crate) fn offload(
    prog: &ProgState,
    name: &[u8],
    ctx: &[u8],
    idx: Option<i32>,
    flags: u8,
) -> bool {
    return_if!(!sys::task::SUPPORTED || flags & 4 == 0, false);
    return_if!(prog.fd < 0 || ctx.len() > 320, false);
    let cpu = some_or_return!(platform::tls(), false);
    // Replay owns the original sample and stack until the nested chain returns.
    let state = some_or_return!(sys::task::thread_state(), false);
    return_if!(!state.sample.get().is_null() || state.pushing.get(), false);
    let depth = state.depth.get();
    let ring = some_or_return!(shm::async_ring::ring(), false);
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
    state.pushing.set(true);
    if cpu.slot.get() < 0 && cpu.cpu.get() == platform::LAZY_UNSET {
        cpu.claim(platform::LAZY_UNSET);
    }
    let (id, cookie, fsbase) = (local_identity(), callback(false), sys::task::tp());
    #[cfg_attr(not(target_os = "linux"), allow(unused_mut, unused_variables))]
    let (mut stack_rsp, mut stack_len) = (0usize, 0usize);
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
        let mut bounds = state.stack.get();
        stack_len = bounds.bytes(stack_rsp, fsbase as usize, max, cache);
        state.stack.set(bounds);
    }
    let (ktime, func_ip) = (clock(sys::os::MONOTONIC), callback(true).unwrap_or(0));
    let tail_depth = if idx.is_some() { depth as u8 } else { 0 };
    let sent = ring.publish_leased(cpu, |frame, stack_buf| {
        // Copy the context prefix into the leased slot and capture user stack when configured.
        let len = ctx.len().min(frame.ctx_buf.len());
        frame.ctx_buf[..len].copy_from_slice(&ctx[..len]);
        #[cfg(target_os = "linux")]
        let copied_stack = stack_buf.get_mut(..stack_len).map_or(0, |dst| {
            let ok = !dst.is_empty() && sys::os::probe_read_into(dst, stack_rsp) == 0;
            u32::from(ok) * dst.len() as u32
        });
        #[cfg(not(target_os = "linux"))]
        let copied_stack = {
            let _ = stack_buf;
            0u32
        };
        (frame.ctx_len, frame.stack_rsp, frame.stack_len) = (len as u32, stack_rsp, copied_stack);
        (frame.tail_call_depth, frame.target_prog_fd) = (tail_depth, prog.fd);
        (frame.target_ticket, frame.pid, frame.tid) = (prog.ticket, (id >> 32) as i32, id as i32);
        (frame.ktime_ns, frame.func_ip, frame.fsbase) = (ktime, func_ip, fsbase);
        (frame.attach_cookie, frame.has_cookie) = (cookie.unwrap_or(0), u8::from(cookie.is_some()));
        frame.comm = comm_bytes().map(|byte| byte as c_char);
        prog.ticket == fd_ticket(prog.fd)
    });
    state.pushing.set(false);
    sent
}
