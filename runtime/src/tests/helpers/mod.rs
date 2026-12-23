// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
// A fixture failure should fail the test with its source location.
#![allow(clippy::unwrap_used)]
extern crate std;
use super::*;
#[cfg(target_os = "linux")]
use crate::sys::helpers::procfs;
use crate::{
    map::dispatch,
    shm::{handler_manager, lock::ShmLock},
    sys::{helpers::getpid, task::active as callback_active},
};
use core::sync::atomic::{AtomicI32, Ordering::SeqCst};
use std::{env, process, thread};

mod buffers;
mod identity;
mod probe;
mod sharing;
mod trace;

extern "C" {
    fn fork() -> i32;
    fn _exit(status: i32) -> !;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn getpagesize() -> i32;
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

unsafe fn wait(pid: i32) -> i32 {
    let mut status = 0;
    assert!(pid > 0);
    assert_eq!(unsafe { waitpid(pid, &mut status, 0) }, pid);
    status
}

pub(crate) unsafe fn child(body: impl FnOnce() -> bool) -> i32 {
    let pid = unsafe { fork() };
    if pid == 0 {
        unsafe { _exit(i32::from(!body())) }
    }
    assert_eq!(unsafe { wait(pid) }, 0);
    pid
}

// Each test touching process-wide callbacks, caches or SHM gets a fresh
// image. Keep the parent's parallel tests out of the fork/atfork paths.
fn isolated(body: impl FnOnce()) {
    if let Some(mut cmd) = crate::tests::reexec() {
        let status = cmd
            .env_remove("BPFTIME_HOST_PROCFS")
            .stdout(process::Stdio::null())
            .status()
            .unwrap();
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
    isolated(|| unsafe {
        bpftime_initialize_global_shm(0);
        assert!(bpftime_global_shm_is_initialized());
        // The mapping stays live, including in children, until process exit.
        bpftime_remove_global_shm();
        body();
        bpftime_destroy_global_shm();
    })
}

unsafe fn preserves_errno<T>(value: i32, f: impl FnOnce() -> T) -> T {
    let p = unsafe { sys::errno() }.cast_mut();
    unsafe { *p = value };
    let result = f();
    assert_eq!(unsafe { *p }, value);
    result
}
