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
fn detach(ctx: Ptr) -> i32 {
    ACTIVE.store(0, Release);
    // Refresh reuses this mapping. Keep its PID registered until exit.
    core::ptr::NonNull::new(ctx).map_or(0, |_| bpftime_attach_ctx_destroy_all(ctx))
}

fn message<'a>(buf: &'a mut [u8], prefix: &str, n: impl Into<i128>, suffix: &str) -> &'a [u8] {
    let (mut digits, mut len) = (core::fmt::NumBuffer::new(), 0);
    for part in [prefix, n.into().format_into(&mut digits), suffix] {
        let dst = some_or_return!(buf.get_mut(len..len + part.len()), &[]);
        dst.copy_from_slice(part.as_bytes());
        len += part.len();
    }
    &buf[..len]
}
// During an update the state is the owning pthread (a non-null user pointer
// on Linux and Darwin). Exit can recognize its own stack without another flag.
const IDLE: usize = 0;
const READY: usize = usize::MAX;
const EXITING: usize = READY - 1;
const STARTING: usize = READY - 2;
const BUSY: i32 = 1;
const INVALID: i32 = -22;
static STATE: AtomicUsize = AtomicUsize::new(IDLE);
static OWNER: AtomicI32 = AtomicI32::new(0);

fn child(pid: i32) -> bool {
    let owner = OWNER.load(Acquire).abs();
    owner != 0 && owner != pid && STATE.load(Acquire) != IDLE
}
fn transition(from: usize, to: usize) -> Result<usize, usize> {
    STATE.compare_exchange(from, to, AcqRel, Acquire)
}
// Both entry points publish through the same claim. Exit always wins the release.
fn run(owner: usize, apply: impl FnOnce() -> i32) -> i32 {
    let (init, mut old) = (owner == STARTING, 0);
    pthread_setcancelstate(i32::from(cfg!(target_os = "linux")), &mut old);
    let result = match transition(if init { IDLE } else { READY }, owner) {
        Ok(_) => {
            if init {
                OWNER.store(-getpid(), Release);
            }
            let rc = apply();
            let next = if init && rc != 0 { IDLE } else { READY };
            if transition(owner, next).is_err() {
                ACTIVE.store(0, Release);
            }
            rc
        }
        Err(IDLE | STARTING | EXITING) => INVALID,
        Err(_) => BUSY,
    };
    pthread_setcancelstate(old, &mut 0);
    result
}
fn exit(tid: usize, mut wait: impl FnMut() -> bool) -> bool {
    loop {
        let current = STATE.load(Acquire);
        return_if!(current == EXITING, false);
        if matches!(current, IDLE | READY | STARTING) || current == tid {
            return_if!(transition(current, EXITING).is_ok(), current != STARTING);
        }
        return_if!(!wait(), false);
    }
}
#[test]
fn exit_during_update() {
    extern crate std;
    let (ready, started) = std::sync::mpsc::channel();
    let (finish, waiting) = std::sync::mpsc::channel();
    assert_eq!(run(STARTING, || 0), 0);
    let worker = std::thread::spawn(move || {
        run(1, || {
            ready.send(()).unwrap();
            waiting.recv().unwrap();
            0
        })
    });
    started.recv().unwrap();
    let mut release = Some(finish);
    assert!(exit(2, || {
        if let Some(tx) = release.take() {
            tx.send(()).unwrap();
        }
        std::thread::yield_now();
        true
    }));
    assert_eq!(worker.join().unwrap(), 0);
    assert_eq!(STATE.load(Acquire), EXITING);

    STATE.store(IDLE, SeqCst);
    assert_eq!(run(STARTING, || 0), 0);
    run(1, || {
        assert!(child(getpid() + 1));
        assert!(!exit(2, || false));
        assert_eq!(run(2, || unreachable!()), BUSY);
        assert!(exit(1, || unreachable!()));
        0
    });
    assert!(!exit(1, || unreachable!()));
}
