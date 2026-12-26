// SPDX-License-Identifier: MIT
#![no_std]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
#[cfg(feature = "bpftime_kernel_user_map")]
use bpftime_kernel_user_map as _;

use bpftime_attach_common::{process_attach_callbacks_suppressed, Addr as Ptr, Str as Args};
#[cfg(feature = "cuda")]
use bpftime_nv_attach_impl::{bpftime_cuda_factory, set_late_ptx};
use bpftime_runtime::{ACTIVE_PRELOAD_PID as ACTIVE, *};
#[cfg(target_os = "linux")]
use bpftime_syscall_trace::*;
use core::ffi::{c_void, CStr};
use core::ptr::{null_mut, NonNull};
use core::sync::atomic::{Ordering::*, *};

mod loader;
use loader::*;

static CTX: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

fn uninstantiated(buf: &mut [u8; 64], n: i32) -> &[u8] {
    let mut d = core::fmt::NumBuffer::new();
    let (a, b) = ("Attach finished with ", " handler(s) not instantiated");
    let mut len = 0;
    for s in [a, n.format_into(&mut d), b] {
        some_or_return!(buf.get_mut(len..len + s.len()), &[]).copy_from_slice(s.as_bytes());
        len += s.len();
    }
    &buf[..len]
}

fn filtered(deny: &[u8], allow: &[u8], argv: &[u8], exe: &[u8]) -> bool {
    let exe = exe.strip_suffix(b" (deleted)").unwrap_or(exe);
    let names = [argv, exe].map(|s| s.rsplit(|&b| b == b'/').next().unwrap_or_default());
    let matches = |list: &[u8]| {
        list.split(|&b| b == b',')
            .map(<[u8]>::trim_ascii)
            .any(|t| !t.is_empty() && names.contains(&t))
    };
    matches(deny) || !allow.is_empty() && !matches(allow)
}

// The first force_reinit wins. Apply overrides only after admission.
fn values<'a>(args: &'a [u8], key: &'static [u8]) -> impl Iterator<Item = &'a [u8]> {
    args.split(|b| matches!(b, b';' | b' ' | b'\t'))
        .filter_map(|s| s.strip_prefix(key))
}

#[test]
fn process_filter() {
    let skip =
        |deny: &[u8], allow: &[u8]| filtered(deny, allow, b"/bin/sh", b"/bin/dash (deleted)");
    assert!(!skip(b"", b""));
    assert!(!skip(b"", b" sh , ,"));
    assert!(!skip(b"", b"bash,\tdash"));
    assert!(skip(b"dash", b"sh"));
    assert!(skip(b"sh", b"dash"));
    assert!(skip(b"", b"ash"));
}

// Startup and refresh both have a single publisher. Exit takes the session
// permanently without waiting on another publisher or its own stack.
const IDLE: u8 = 0;
const STARTING: u8 = 1;
const READY: u8 = 2;
const UPDATING: u8 = 3;
const EXITING: u8 = 4;
const BUSY: i32 = 1;

static STATE: AtomicU8 = AtomicU8::new(IDLE);
static OWNER: AtomicI32 = AtomicI32::new(0);

fn child() -> bool {
    let owner = OWNER.load(Acquire);
    owner != 0 && owner != getpid() && STATE.load(Acquire) != IDLE
}

// Both entry points publish through the same claim. Exit always wins the release.
fn run(owner: u8, apply: impl FnOnce() -> i32) -> i32 {
    let cas = |from, to| STATE.compare_exchange(from, to, AcqRel, Acquire);
    let from = if owner == STARTING { IDLE } else { READY };
    let mut old = 0;
    // PTHREAD_CANCEL_DISABLE is 1 on Linux and 0 on Darwin.
    pthread_setcancelstate(cfg!(target_os = "linux") as i32, &mut old);
    let result = match cas(from, owner) {
        Ok(prev) => {
            if prev == IDLE {
                OWNER.store(getpid(), Release);
            }
            // Exit can take the session between the claim and publication.
            let ok = STATE.load(Acquire) == owner;
            let rc = if ok { apply() } else { INVALID };
            if cas(owner, if rc == 0 { READY } else { prev }).is_err() {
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
