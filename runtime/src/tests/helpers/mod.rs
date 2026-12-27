// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
// A fixture failure should fail the test with its source location.
#![allow(clippy::unwrap_used)]
extern crate std;
use super::*;
use crate::{
    map::dispatch,
    shm::{handler_manager, lock::ShmLock},
    sys::{os::getpid, task::active as callback_active, EBUSY, EINVAL},
};
use core::sync::atomic::{AtomicI32, Ordering::SeqCst};
use std::{env, process, thread};

mod buffers;
mod identity;
mod probe;
mod sharing;
mod trace;

use crate::tests::{_exit, preserves_errno, wait};

unsafe fn child(body: impl FnOnce() -> bool) -> i32 {
    let pid = unsafe { crate::tests::fork_run(body) };
    assert_eq!(wait(pid), 0);
    pid
}

// Each test touching process-wide callbacks, caches or SHM gets a fresh
// image. Keep the parent's parallel tests out of the fork/atfork paths.
fn isolated(body: impl FnOnce()) {
    if let Some(mut cmd) = crate::tests::reexec() {
        let status = cmd.env_remove("BPFTIME_HOST_PROCFS").status().unwrap();
        assert!(status.success(), "{status}");
        return;
    }
    env::set_var(
        "BPFTIME_GLOBAL_SHM_NAME",
        std::format!("bpf-test-{}", process::id()),
    );
    unsafe {
        startup();
        assert!(PROCESS.fork_ready.load(Acquire));
    }
    body()
}

fn shared(body: impl FnOnce()) {
    isolated(|| crate::tests::with_segment(true, body))
}
