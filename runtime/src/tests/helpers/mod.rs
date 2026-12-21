// SPDX-License-Identifier: MIT
// A fixture failure should fail the test with its source location.
#![allow(clippy::unwrap_used)]
extern crate std;
use super::*;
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
    assert_eq!(waitpid(pid, &mut status, 0), pid);
    status
}

unsafe fn child(body: impl FnOnce() -> bool) -> i32 {
    let pid = fork();
    if pid == 0 {
        _exit(i32::from(!body()))
    }
    assert_eq!(wait(pid), 0);
    pid
}

// Each test touching process-wide callbacks, caches or SHM gets a fresh
// image. Keep the parent's parallel tests out of the fork/atfork paths.
fn isolated(body: impl FnOnce()) {
    let thread = thread::current();
    let name = thread.name().unwrap();
    if env::var("BPFTIME_HELPER_CASE").as_deref() != Ok(name) {
        let status = process::Command::new(env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture"])
            .env("BPFTIME_HELPER_CASE", name)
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
        assert_eq!({ FORK_STATUS }, 0);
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
    #[cfg(target_os = "linux")]
    let p = procfs::__errno_location().cast_mut();
    #[cfg(target_os = "macos")]
    let p = __error().cast_mut();
    *p = value;
    let result = f();
    assert_eq!(*p, value);
    result
}
