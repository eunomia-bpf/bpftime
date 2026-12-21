// SPDX-License-Identifier: MIT
use super::{
    helpers::{active, tls},
    platform,
};
use crate::{ffi::*, prog::helpers::algorithms};
use core::{
    ptr::{copy_nonoverlapping, null_mut},
    sync::atomic::Ordering::{Acquire, Relaxed, Release},
};

pub unsafe fn generation() -> u64 {
    if (*tls()).sample.is_null() {
        async_generation()
    } else {
        0
    }
}
pub unsafe fn drop_targets(mut p: *const ProgState) {
    while !p.is_null() {
        let next = (*p).next;
        destroy_program((*p).owner);
        p = next.cast();
    }
}
// Only a test-run scope retains newly loaded targets, never a host callback.
unsafe fn target(fd: i32) -> (*const ProgState, bool) {
    let cache = (*tls()).cache;
    let mut p = if cache.is_null() {
        attached_program(fd)
    } else {
        (*cache).cast()
    };
    while !p.is_null() {
        if (*p).fd == fd {
            return (p, false);
        }
        p = (*p).next.cast();
    }
    if active() {
        return (p, false);
    }
    let new = create_program(fd);
    if !new.is_null() && !cache.is_null() {
        (*new).next = *cache;
        *cache = new.cast();
    }
    (new, cache.is_null())
}
pub unsafe fn run(ctx: u64, map: i32, index: i32) -> i64 {
    if bpftime_is_prog_array(map) == 0 {
        return -1;
    }
    let entry = bpftime_map_lookup_elem_with_origin(map, (&raw const index).cast(), true);
    if entry.is_null() {
        return -1;
    }
    let fd = entry.cast::<i32>().read_unaligned();
    let user = bpftime_is_prog_fd(fd) != 0;
    let t = tls();
    let depth = (*t).depth;
    if user && depth >= if (*t).sample.is_null() { 32 } else { 128 } {
        return -1;
    }
    let (base, len, link) = platform::tls().entry.get();
    let n = algorithms::tail_context(ctx, base, len, user);
    let mut scratch = [0u8; 64];
    let (next, len) = if n <= 64 {
        if n > 0 {
            copy_nonoverlapping(ctx as *const u8, scratch.as_mut_ptr(), n)
        }
        (scratch.as_mut_ptr().cast(), 64)
    } else {
        (ctx as Ptr, n)
    };
    let mut ret = 0;
    let rc = if user {
        let (p, owned) = target(fd);
        if p.is_null() {
            return -1;
        }
        (*t).depth = depth + 1;
        let gen = generation();
        let rc = if gen != 0 && offload(p, next, len, Some(index), bpftime_rs_async_flags(p, gen)) {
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
        super::helpers::close(fd);
        rc
    };
    if rc < 0 {
        return -1;
    }
    platform::tls().tail.set((true, ret));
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
    if !super::task::SUPPORTED
        || flags & 4 == 0
        || (*t).pushing
        || (*p).fd < 0
        || n > 320
        || (ctx.is_null() && n != 0)
    {
        return false;
    }
    if let Some(idx) = index {
        if !bpftime_rs_trigger((*p).name, idx) {
            return false;
        }
    }
    (*t).pushing = true;
    let mut counts = [null_mut(); 2];
    let mut stack = null_mut();
    let mut max = 0;
    let lease = platform::tls();
    let i = if lease.slot.get() < 0 && lease.cpu.get() == platform::LAZY_UNSET {
        lease.claim(platform::LAZY_UNSET)
    } else {
        lease.slot.get()
    };
    let s = async_frame(i, &mut stack, &mut max, counts.as_mut_ptr());
    let ok = !s.is_null() && (*s).ready.load(Acquire) == 0;
    if ok {
        if n != 0 {
            copy_nonoverlapping(ctx.cast::<u8>(), (&raw mut (*s).ctx_buf).cast(), n)
        }
        (*s).ctx_len = n as u32;
        (*s).target_prog_fd = (*p).fd;
        let id = local_identity();
        (*s).pid = (id >> 32) as i32;
        (*s).tid = id as i32;
        (*s).tail_call_depth = if index.is_some() { (*t).depth as u8 } else { 0 };
        (*s).ktime_ns = bpftime_rs_clock(algorithms::MONOTONIC);
        (*s).comm = [0; 16];
        comm((&raw mut (*s).comm).cast(), 16);
        (*s).attach_cookie = 0;
        (*s).has_cookie = bpftime_get_current_thread_cookie(&raw mut (*s).attach_cookie) as u8;
        (*s).func_ip = callback_value(true, &mut false);
        (*s).fsbase = super::task::tp();
        (*s).stack_len = 0;
        (*s).stack_rsp = 0;
        #[cfg(target_os = "linux")]
        if flags & 8 != 0 && !stack.is_null() {
            let off = if cfg!(target_arch = "x86_64") {
                19 * 8
            } else {
                31 * 8
            };
            if n >= off + 8 {
                let sp = ctx.byte_add(off).cast::<usize>().read_unaligned();
                (*s).stack_rsp = sp;
                let len =
                    (*t).stack
                        .bytes(sp, (*s).fsbase as usize, max as usize, FORK_STATUS == 0);
                if len > 0 && super::helpers::probe_copy(0, stack as usize, sp, len, false) == 0 {
                    (*s).stack_len = len as u32
                }
            }
        }
        (*s).executing.store(0, Relaxed);
        (*s).ready.store(1, Release);
    }
    if let Some(count) = counts[ok as usize].as_ref() {
        count.fetch_add(1, Relaxed);
    }
    (*t).pushing = false;
    ok
}
