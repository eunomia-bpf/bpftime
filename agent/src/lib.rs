// SPDX-License-Identifier: MIT
#![no_std]
#[cfg(feature = "bpftime_kernel_user_map")]
use bpftime_kernel_user_map as _;

use bpftime_runtime::{ACTIVE_PRELOAD_PID as ACTIVE, *};
use core::ffi::{c_char, c_void, CStr};
use core::ptr::null_mut;
use core::sync::atomic::{Ordering::*, *};
#[cfg(target_os = "linux")]
use {bpftime_attach_common::linux, bpftime_syscall_trace::*, dlopen::*, ipc::*};

#[cfg(target_os = "linux")]
mod dlopen;
#[cfg(target_os = "linux")]
mod ipc;
mod loader;
use loader::*;

type Args = *const c_char;
type Ptr = *mut c_void;
static CTX: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

fn join<'a>(buf: &'a mut [u8], parts: [&[u8]; 3]) -> Option<&'a [u8]> {
    let mut len = 0;
    for part in parts {
        buf.get_mut(len..len + part.len())?.copy_from_slice(part);
        len += part.len();
    }
    Some(&buf[..len])
}

fn message<'a>(buf: &'a mut [u8], prefix: &str, n: i32, suffix: &str) -> &'a [u8] {
    let mut digits = core::fmt::NumBuffer::new();
    let parts = [prefix, n.format_into(&mut digits), suffix];
    join(buf, parts.map(str::as_bytes)).unwrap_or_default()
}

fn detach(ctx: Ptr) -> i32 {
    ACTIVE.store(0, Release);
    // Refresh reuses this mapping. Keep its PID registered until exit.
    core::ptr::NonNull::new(ctx).map_or(0, |_| bpftime_attach_ctx_destroy_all(ctx))
}

// Startup and refresh both have a single publisher. Exit takes the session
// permanently without waiting on another publisher or its own stack.
const IDLE: u8 = 0;
const STARTING: u8 = 1;
const READY: u8 = 2;
const UPDATING: u8 = 3;
const EXITING: u8 = 4;
const BUSY: i32 = 1;
const INVALID: i32 = -22;

static STATE: AtomicU8 = AtomicU8::new(IDLE);
static OWNER: AtomicI32 = AtomicI32::new(0);

fn child(pid: i32) -> bool {
    let owner = OWNER.load(Acquire);
    owner != 0 && owner != pid && STATE.load(Acquire) != IDLE
}

// Both entry points publish through the same claim. Exit always wins the release.
fn run(owner: u8, apply: impl FnOnce() -> i32) -> i32 {
    let transition = |from, to| STATE.compare_exchange(from, to, AcqRel, Acquire);
    let from = if owner == STARTING { IDLE } else { READY };
    let mut old = 0;
    const PTHREAD_CANCEL_DISABLE: i32 = cfg!(target_os = "linux") as i32;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &mut old);
    let result = match transition(from, owner) {
        Ok(previous) => {
            if previous == IDLE {
                OWNER.store(getpid(), Release);
            }
            // Exit can take the session between the claim and publication.
            let claimed = STATE.load(Acquire) == owner;
            let rc = if claimed { apply() } else { INVALID };
            let next = if rc == 0 { READY } else { previous };
            if transition(owner, next).is_err() {
                // Exit cannot wait on a partially initialized context. Finish
                // any publication that raced shutdown on the owning thread.
                fini();
            }
            rc
        }
        Err(IDLE | STARTING | EXITING) => INVALID,
        Err(_) => BUSY,
    };
    pthread_setcancelstate(old, &mut 0);
    result
}
