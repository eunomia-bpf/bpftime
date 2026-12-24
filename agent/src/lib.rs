// SPDX-License-Identifier: MIT
#![no_std]
#[cfg(feature = "bpftime_kernel_user_map")]
use bpftime_kernel_user_map as _;
use bpftime_runtime::{ACTIVE_PRELOAD_PID as ACTIVE, *};
use core::ffi::{c_char, c_void, CStr};
use core::ptr::null_mut;
use core::sync::atomic::{Ordering::*, *};
#[cfg(target_os = "linux")]
use {
    bpftime_attach_base::{linux, tls},
    bpftime_syscall_trace::*,
    dlopen::*,
    ipc::*,
};
#[cfg(target_os = "linux")]
mod dlopen;
#[cfg(target_os = "linux")]
mod ipc;
mod loader;
mod session;
use loader::*;
use session::*;

type Args = *const c_char;
type Ptr = *mut c_void;
static CTX: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
fn detach(ctx: Ptr) -> i32 {
    ACTIVE.store(0, Release);
    // Refresh reuses this mapping. Keep its PID registered until exit.
    core::ptr::NonNull::new(ctx).map_or(0, |_| bpftime_attach_ctx_destroy_all(ctx))
}

fn update_session(data: Option<&[u8]>) -> i32 {
    return_if!(child(getpid()), INVALID);
    update(pthread_self(), || {
        #[cfg(target_os = "linux")]
        let _scope = enter_loader();
        data.map_or_else(|| detach(CTX.load(Acquire)), refresh)
    })
}

fn message<'a>(buf: &'a mut [u8], prefix: &str, n: impl Into<i128>, suffix: &str) -> &'a [u8] {
    let mut digits = core::fmt::NumBuffer::new();
    let parts = [prefix, n.into().format_into(&mut digits), suffix];
    let out = buf
        .get_mut(..parts.map(str::len).iter().sum())
        .unwrap_or_default();
    for (dst, byte) in out.iter_mut().zip(parts.into_iter().flat_map(str::bytes)) {
        *dst = byte;
    }
    out
}
