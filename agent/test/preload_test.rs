// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
#![cfg(target_os = "linux")]
//! Linux integration tests run serially because the runtime owns one global session.
use bpftime_attach_common::{Addr as Ptr, Str};
use bpftime_runtime::*;
use std::ffi::{CStr, CString};
use std::{env, mem::DropGuard, process};

mod fixture;
use fixture::*;

#[cfg(feature = "uprobes")]
#[path = "dlopen_test.rs"]
mod dlopen;

extern "C" {
    fn dlopen(path: Str, flags: i32) -> Ptr;
    fn dlsym(handle: Ptr, name: Str) -> Ptr;
    fn dlclose(handle: Ptr) -> i32;
}

fn with_symbol(path: &str, name: &CStr, run: impl FnOnce(Ptr)) {
    let path = CString::new(path).unwrap();
    let handle = unsafe { dlopen(path.as_ptr(), 2) }; // RTLD_NOW
    assert!(!handle.is_null(), "{path:?}");
    let _library = DropGuard::new(handle, |h| assert_eq!(unsafe { dlclose(h) }, 0));
    let symbol = unsafe { dlsym(handle, name.as_ptr()) };
    assert!(!symbol.is_null(), "{name:?}");
    run(symbol);
}

#[test]
fn process_filter_shell() {
    let drain = || drain_logs(&mut [LogRecord::EMPTY; 64]);
    let _session = session();
    drain();
    let log = env::temp_dir().join(format!("bpftime-filter-{}.log", process::id()));
    for filter in [
        None,
        Some((DENY, "sh")),
        Some((ALLOW, "definitely-not-a-shell")),
    ] {
        let output = preloaded("/bin/sh", PRELOAD)
            .envs(filter)
            .env("HOME", "/proc/bpftime-unwritable-home")
            .env("BPFTIME_LOG_OUTPUT", &log)
            .args(["-c", "echo process-filter-e2e-ok"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert_eq!(output.stdout, b"process-filter-e2e-ok\n");
        assert!(output.stderr.is_empty(), "{output:?}");
        assert!(!log.exists());
        assert_eq!(drain() > 0, filter.is_none());
    }
}

#[test]
fn process_filter_keeps_syscall_hook() {
    bpftime_attach_common::syscall_entry! { original(_args) { 0 } }
    let exe = env::current_exe().unwrap();
    env::set_var(DENY, exe.file_name().unwrap());
    env::remove_var(ALLOW);
    let callback = c"_bpftime__setup_syscall_trace_callback";
    with_symbol(PRELOAD, callback, |symbol| {
        let setup: unsafe extern "C" fn(&mut Ptr) = unsafe { std::mem::transmute(symbol) };
        let mut hook = original as Ptr;
        unsafe { setup(&mut hook) };
        assert_eq!(hook, original as Ptr);
    });
    env::remove_var(DENY);
}
