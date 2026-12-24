// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use crate::{
    map::Key,
    sys::{platform, platform::LAZY_UNSET},
    *,
};
use core::{ptr::copy_nonoverlapping, sync::atomic::Ordering::*};

/// # Safety
/// Supply the head of a live, exclusively owned program cache.
pub unsafe fn drop_targets(mut p: *const ProgState) {
    while let Some(prog) = unsafe { p.as_ref() } {
        p = prog.next.cast();
        unsafe { destroy_program(prog.owner) };
    }
}

// Only a test-run scope retains newly loaded targets, never a host callback.
unsafe fn target(fd: i32, cache: *mut Key, mut run: impl FnMut(&ProgState) -> i64) -> i64 {
    if let Some(head) = unsafe { cache.as_ref() } {
        let mut p = head.cast::<ProgState>();
        while let Some(prog) = unsafe { p.as_ref() } {
            return_if!(prog.fd == fd && prog.ticket == fd_ticket(fd), run(prog));
            p = prog.next.cast();
        }
    } else if let Some(rc) = attached_program(fd, &mut run) {
        return rc;
    }
    return_if!(sys::task::active(), -1);
    let p = create_program(fd);
    let prog = some_or_return!(unsafe { p.as_mut() }, -1);
    if let Some(head) = unsafe { cache.as_mut() } {
        prog.next = core::mem::replace(head, p.cast());
        return run(prog);
    }
    let rc = run(prog);
    unsafe { drop_targets(p) };
    rc
}

pub unsafe fn run(ctx: u64, map: i32, index: i32) -> i64 {
    let slab = some_or_return!(unsafe { map_slab(map) }, -1);
    return_if!(slab.plan.ty != PROG_ARRAY, -1);
    let entry = unsafe { slab.lookup(map, (&raw const index).cast(), -1, &mut 0) };
    return_if!(entry.is_null(), -1);
    let fd = unsafe { sys::read_key(entry) as i32 };
    let user = is_program(fd);
    let t = tls();
    return_if!(t.is_null(), -1);
    let cpu = some_or_return!(platform::tls(), -1);
    let depth = unsafe { (*t).depth };
    return_if!(user && depth >= 128, -1);
    let (base, len, link) = cpu.entry.get();
    // A userspace target shares large register contexts (including writes).
    // Kernel targets and short aliases use a zero-padded 64-byte copy. Outside
    // the entry region, the verifier must ensure a replacement BPF stack
    // context has 64 readable bytes: r1 carries no size (#699).
    let mut scratch = [0u8; 64];
    let remaining = len.saturating_sub(ctx.wrapping_sub(base) as usize);
    let size = scratch.len();
    let (next, len) = if user && ctx != 0 && remaining > size {
        (ctx as Ptr, remaining)
    } else {
        if ctx != 0 {
            let n = match remaining {
                0 => size,
                n => n.min(size),
            };
            unsafe { copy_nonoverlapping(ctx as Key, scratch.as_mut_ptr(), n) };
        }
        (scratch.as_mut_ptr().cast(), size)
    };
    let mut ret = 0;
    let rc = if user {
        // Nested calls share the thread state. Keep only the program borrowed.
        unsafe {
            target(fd, (*t).cache, |prog| {
                (*t).depth = depth + 1;
                let rc = if offload(prog, next, len, Some(index), async_flags(prog)) {
                    0
                } else {
                    rs_exec(prog, next, len, &mut ret, false, link)
                };
                (*t).depth = depth;
                rc as i64
            })
        }
    } else {
        let rc = match kernel() {
            Some(k) => unsafe { (k.run)(fd, next, len, &mut ret) },
            None => -1,
        };
        #[cfg(target_os = "linux")]
        sys::shm::close(fd);
        rc
    };
    return_if!(rc < 0, -1);
    cpu.tail.set(Some(ret));
    0
}

pub unsafe fn offload(p: &ProgState, ctx: Ptr, n: usize, index: Option<i32>, flags: u8) -> bool {
    return_if!(!sys::task::SUPPORTED || flags & 4 == 0, false);
    return_if!(p.fd < 0 || n > 320 || (ctx.is_null() && n != 0), false);
    let cpu = some_or_return!(platform::tls(), false);
    let t = tls();
    // Replay owns the original sample and stack until the nested chain returns.
    return_if!(t.is_null() || unsafe { !(*t).sample.is_null() }, false);
    return_if!(unsafe { (*t).pushing }, false);
    let ring = some_or_return!(sys::shm::ring(), false);
    if let Some(idx) = index {
        let name = unsafe { name_bytes(p.name) };
        let hits: &core::cell::Cell<[u8]> = &cpu.hits;
        let rules = ring.rules.iter().take(ring.rule_count as usize);
        // Count every matching rule, even after a previous rule fired.
        let mut triggered = false;
        for (rule, counter) in rules.zip(hits.as_slice_of_cells()) {
            if rule.matches(name, idx) {
                counter.set(counter.get().saturating_add(1));
                triggered |= counter.get() >= rule.nth;
            }
        }
        return_if!(!triggered, false);
    }
    unsafe { (*t).pushing = true };
    let mut i = cpu.slot.get();
    if i < 0 && cpu.cpu.get() == LAZY_UNSET {
        i = cpu.claim(LAZY_UNSET);
    }

    // Hold one validated ring view throughout the reservation. The lease
    // and empty slot give this producer the payload; keep the frame raw
    // because other threads can still read its atomic flags.
    let slot = ring
        .slot(i as u32)
        .zip(ring.flags(i as u32))
        .filter(|(_, (_, ready, _))| ready.load(Acquire) == 0);
    if let Some((slot, (_, ready, executing))) = slot {
        let s = unsafe { &raw mut (*slot).frame };
        unsafe {
            if n != 0 {
                copy_nonoverlapping(ctx.cast(), (*s).ctx_buf.as_mut_ptr(), n);
            }
            (*s).ctx_len = n as u32;
            (*s).target_prog_fd = p.fd;
            (*s).target_ticket = p.ticket;
            let id = local_identity();
            (*s).pid = (id >> 32) as i32;
            (*s).tid = id as i32;
            (*s).tail_call_depth = if index.is_some() { (*t).depth as u8 } else { 0 };
            (*s).ktime_ns = clock(sys::os::MONOTONIC);
            comm((*s).comm.as_mut_ptr(), 16);
            let cookie = callback(false);
            (*s).attach_cookie = cookie.unwrap_or(0);
            (*s).has_cookie = cookie.is_some() as u8;
            (*s).func_ip = callback(true).unwrap_or(0);
            (*s).fsbase = sys::task::tp();
            (*s).stack_len = 0;
            (*s).stack_rsp = 0;
        }
        #[cfg(target_os = "linux")]
        {
            let sp_index = if cfg!(target_arch = "x86_64") { 19 } else { 31 };
            let max = ring.max_stack_bytes as usize;
            if flags & 8 != 0 && max != 0 && n >= (sp_index + 1) * 8 {
                // The saved SP fits in ctx. Only the kernel reads the user stack.
                let sp = unsafe { ctx.cast::<usize>().add(sp_index).read_unaligned() };
                unsafe { (*s).stack_rsp = sp };
                let cache = PROCESS.fork_ready.load(Relaxed);
                let len = unsafe { (*t).stack.bytes(sp, (*s).fsbase as usize, max, cache) };
                let stack = ring_stack(ring.offset(0).cast(), i);
                if len > 0 && unsafe { sys::os::probe_copy(0, stack as usize, sp, len, false) } == 0
                {
                    unsafe { (*s).stack_len = len as u32 };
                }
            }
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
    unsafe { (*t).pushing = false };
    slot.is_some()
}
