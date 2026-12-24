// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
#![cfg(target_os = "linux")]
//! Linux integration tests run serially because the runtime owns one global session.
use bpftime_attach_common::{Addr as Ptr, Str};
use bpftime_runtime::*;
use std::ffi::{CStr, CString, OsStr};
use std::process::{self, Command};
use std::{env, mem::DropGuard, ops::Deref, path::PathBuf};

#[cfg(feature = "uprobes")]
#[path = "dlopen_test.rs"]
mod dlopen;

const PRELOAD: &str = env!("PRELOAD");
const DENY: &str = "BPFTIME_AGENT_DENY_PROCESS";
const ALLOW: &str = "BPFTIME_AGENT_ALLOW_PROCESS";
const IPC: &str = "BPFTIME_ENABLE_AGENT_IPC";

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

fn named_session(label: &str) -> impl Deref<Target = PathBuf> {
    let name = format!("bpftime-{label}-{}", process::id());
    env::set_var("BPFTIME_GLOBAL_SHM_NAME", &name);
    DropGuard::new(PathBuf::from("/dev/shm").join(name), |_| unsafe {
        bpftime_destroy_global_shm();
        bpftime_remove_global_shm();
    })
}

fn session() -> impl Deref<Target = PathBuf> {
    let shm = named_session("preload");
    unsafe { bpftime_initialize_global_shm(0) };
    assert!(bpftime_global_shm_is_initialized());
    shm
}

fn preloaded(exe: &str, library: impl AsRef<OsStr>) -> Command {
    let mut cmd = Command::new(exe);
    cmd.env("LD_PRELOAD", library);
    for key in [DENY, ALLOW, "BPFTIME_USED", IPC] {
        cmd.env_remove(key);
    }
    cmd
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
