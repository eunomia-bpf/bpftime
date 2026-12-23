// SPDX-License-Identifier: MIT
#[cfg(target_os = "linux")]
use super::ring_stack;
use super::{
    async_flags, attached_program, bpftime_async_ring, bpftime_map_lookup_elem_with_origin,
    bpftime_rs_exec, callback, clock, comm, create_program, destroy_program, fd_ticket, is_program,
    kernel_run, local_identity, map_type, ring_slot, trigger, Execution, LeaseFrame, ProgState,
    Ptr, PROG_ARRAY,
};
use crate::{
    prog::helpers::algorithms,
    sys::{
        self, platform,
        task::{active, tls},
    },
};
use core::{
    ptr::copy_nonoverlapping,
    sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release},
};
/// # Safety
/// Supply the head of a live, exclusively owned program cache.
pub unsafe fn drop_targets(mut p: *const ProgState) {
    while !p.is_null() {
        let next = (*p).next;
        destroy_program((*p).owner);
        p = next.cast();
    }
}
// Only a test-run scope retains newly loaded targets, never a host callback.
unsafe fn target(
    fd: i32,
    cache: *mut *const u8,
    frame: &mut Option<LeaseFrame>,
) -> (*const ProgState, bool, Option<Execution<'_>>) {
    let (mut p, lease) = if cache.is_null() {
        attached_program(fd, frame)
    } else {
        ((*cache).cast(), None)
    };
    while let Some(prog) = p.as_ref() {
        return_if!(
            prog.fd == fd && prog.ticket == fd_ticket(fd),
            (p, false, lease)
        );
        p = prog.next.cast();
    }
    return_if!(active(), (p, false, None));
    let new = create_program(fd);
    if !new.is_null() && !cache.is_null() {
        (*new).next = *cache;
        *cache = new.cast();
    }
    (new, cache.is_null(), None)
}
pub unsafe fn run(ctx: u64, map: i32, index: i32) -> i64 {
    return_if!(map_type(map) != PROG_ARRAY, -1);
    let entry = bpftime_map_lookup_elem_with_origin(map, (&raw const index).cast(), true);
    return_if!(entry.is_null(), -1);
    let fd = entry.cast::<i32>().read_unaligned();
    let user = is_program(fd);
    let t = tls();
    return_if!(t.is_null(), -1);
    let cpu = some_or_return!(platform::tls(), -1);
    let depth = (*t).depth;
    return_if!(
        user && depth >= if (*t).sample.is_null() { 32 } else { 128 },
        -1
    );
    let (base, len, link) = cpu.entry.get();
    let n = algorithms::tail_context(ctx, base, len, user);
    let mut scratch = [0u8; 64];
    let (next, len) = if n <= scratch.len() {
        if n > 0 {
            copy_nonoverlapping(ctx as *const u8, scratch.as_mut_ptr(), n)
        }
        (scratch.as_mut_ptr().cast(), scratch.len())
    } else {
        (ctx as Ptr, n)
    };
    let mut ret = 0;
    let rc = if user {
        let mut frame = None;
        let (p, owned, _lease) = target(fd, (*t).cache, &mut frame);
        return_if!(p.is_null(), -1);
        (*t).depth = depth + 1;
        let rc = if offload(p, next, len, Some(index), async_flags(p)) {
            0
        } else {
            bpftime_rs_exec(p, next, len, &mut ret, false, link)
        };
        (*t).depth = depth;
        if owned {
            drop_targets(p)
        }
        rc as i64
    } else {
        let rc = kernel_run(fd, next, len, &mut ret);
        #[cfg(target_os = "linux")]
        sys::shm::close(fd);
        rc
    };
    return_if!(rc < 0, -1);
    cpu.tail.set((true, ret));
    0
}
pub unsafe fn offload(
    p: *const ProgState,
    ctx: Ptr,
    n: usize,
    index: Option<i32>,
    flags: u8,
) -> bool {
    let t = tls();
    return_if!(t.is_null(), false);
    let cpu = some_or_return!(platform::tls(), false);
    // Replay owns the original sample and stack until the nested chain returns.
    return_if!(
        !(*t).sample.is_null()
            || !sys::task::SUPPORTED
            || flags & 4 == 0
            || (*t).pushing
            || (*p).fd < 0
            || n > 320
            || (ctx.is_null() && n != 0),
        false
    );
    return_if!(index.is_some_and(|idx| !trigger((*p).name, idx)), false);
    let raw_ring = bpftime_async_ring();
    let ring = some_or_return!(raw_ring.as_ref(), false);
    (*t).pushing = true;
    let mut i = cpu.slot.get();
    if i < 0 && cpu.cpu.get() == platform::LAZY_UNSET {
        i = cpu.claim(platform::LAZY_UNSET);
    }

    let slot = ring_slot(raw_ring, i);
    let ok = !slot.is_null() && (*slot).frame.ready.load(Acquire) == 0;
    let count = if ok {
        let s = &raw mut (*slot).frame;
        if n != 0 {
            copy_nonoverlapping(ctx.cast::<u8>(), (&raw mut (*s).ctx_buf).cast(), n)
        }
        (*s).ctx_len = n as u32;
        (*s).target_prog_fd = (*p).fd;
        (*s).target_ticket = (*p).ticket;
        let id = local_identity();
        (*s).pid = (id >> 32) as i32;
        (*s).tid = id as i32;
        (*s).tail_call_depth = if index.is_some() { (*t).depth as u8 } else { 0 };
        (*s).ktime_ns = clock(algorithms::MONOTONIC);
        (*s).comm = [0; 16];
        comm((&raw mut (*s).comm).cast(), 16);
        let cookie = callback(false);
        (*s).attach_cookie = cookie.unwrap_or(0);
        (*s).has_cookie = cookie.is_some() as u8;
        (*s).func_ip = callback(true).unwrap_or(0);
        (*s).fsbase = sys::task::tp();
        (*s).stack_len = 0;
        (*s).stack_rsp = 0;
        #[cfg(target_os = "linux")]
        if flags & 8 != 0 && ring.max_stack_bytes != 0 {
            let stack = ring_stack(raw_ring, i);
            let sp_index = if cfg!(target_arch = "x86_64") { 19 } else { 31 };
            let off = sp_index * 8;
            if n >= off + 8 {
                let sp = ctx.byte_add(off).cast::<usize>().read_unaligned();
                (*s).stack_rsp = sp;
                let len = (*t).stack.bytes(
                    sp,
                    (*s).fsbase as usize,
                    ring.max_stack_bytes as usize,
                    sys::task::PROCESS.fork_ready.load(Relaxed),
                );
                if len > 0 && sys::helpers::probe_copy(0, stack as usize, sp, len, false) == 0 {
                    (*s).stack_len = len as u32
                }
            }
        }
        (*s).executing.store(0, Relaxed);
        (*s).ready.swap(1, AcqRel);
        // Still holding the lease. Either reset cleared ready or our swap
        // acquired its invalidation and we must discard this old target.
        if (*p).ticket != fd_ticket((*p).fd) {
            (*s).ready.store(0, Release);
        }
        &ring.enqueued
    } else {
        &ring.sync_fallbacks
    };
    count.fetch_add(1, Relaxed);
    (*t).pushing = false;
    ok
}
