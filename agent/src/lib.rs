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

fn message<'a>(buf: &'a mut [u8], prefix: &str, n: i32, suffix: &str) -> &'a [u8] {
    let mut digits = core::fmt::NumBuffer::new();
    let mut len = 0;
    for part in [prefix, n.format_into(&mut digits), suffix] {
        let dst = some_or_return!(buf.get_mut(len..len + part.len()), &[]);
        dst.copy_from_slice(part.as_bytes());
        len += part.len();
    }
    &buf[..len]
}

fn detach(ctx: Ptr) -> i32 {
    ACTIVE.store(0, Release);
    // Refresh reuses this mapping. Keep its PID registered until exit.
    core::ptr::NonNull::new(ctx).map_or(0, |_| bpftime_attach_ctx_destroy_all(ctx))
}

// Startup and refresh both have a single publisher. Exit takes the session
// permanently, draining only a concurrent update, never its own stack.
const IDLE: u8 = 0;
const STARTING: u8 = 1;
const READY: u8 = 2;
const UPDATING: u8 = 3;
const EXITING: u8 = 4;
const BUSY: i32 = 1;
const INVALID: i32 = -22;

static STATE: AtomicU8 = AtomicU8::new(IDLE);
static UPDATER: AtomicUsize = AtomicUsize::new(0);
static OWNER: AtomicI32 = AtomicI32::new(0);

fn child(pid: i32) -> bool {
    let owner = OWNER.load(Acquire).abs();
    owner != 0 && owner != pid && STATE.load(Acquire) != IDLE
}

// Both entry points publish through the same claim. Exit always wins the release.
fn run(owner: u8, apply: impl FnOnce() -> i32) -> i32 {
    let transition = |from, to| STATE.compare_exchange(from, to, AcqRel, Acquire);
    let init = owner == STARTING;
    let mut old = 0;
    const PTHREAD_CANCEL_DISABLE: i32 = cfg!(target_os = "linux") as i32;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &mut old);
    let result = match transition(if init { IDLE } else { READY }, owner) {
        Ok(_) => {
            match owner {
                STARTING => OWNER.store(-getpid(), Release),
                _ => UPDATER.store(pthread_self(), SeqCst),
            }
            // Pair with the exit swap and updater read, even between claim and publication.
            let claimed = STATE.load(SeqCst) == owner;
            let rc = if claimed { apply() } else { INVALID };
            UPDATER.store(0, Release);
            let next = if init && rc != 0 { IDLE } else { READY };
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
