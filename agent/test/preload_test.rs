// SPDX-License-Identifier: MIT
//! Linux integration tests run serially because the runtime owns one global session.
use std::env;
use std::ffi::{c_char, c_void, CStr, CString};
use std::process::{self, Command};

#[cfg(feature = "uprobes")]
#[path = "dlopen_test.rs"]
mod dlopen;

const PRELOAD: &str = env!("PRELOAD");
const DENY: &str = "BPFTIME_AGENT_DENY_PROCESS";
const ALLOW: &str = "BPFTIME_AGENT_ALLOW_PROCESS";
type Ptr = *mut c_void;

#[repr(C)]
struct LogRecord {
    level: i32,
    len: u32,
    data: [u8; 1008],
}

#[link(name = "bpftime_test_runtime")]
extern "C" {
    fn bpftime_initialize_global_shm(mode: i32);
    fn bpftime_global_shm_is_initialized() -> bool;
    fn bpftime_destroy_global_shm();
    fn bpftime_remove_global_shm();
    fn bpftime_shm_log_ring_drain(out: *mut LogRecord, capacity: usize) -> usize;
    fn dlopen(path: *const c_char, flags: i32) -> Ptr;
    fn dlsym(handle: Ptr, name: *const c_char) -> Ptr;
    fn dlclose(handle: Ptr) -> i32;
}

fn with_symbol(path: &str, name: &CStr, run: impl FnOnce(Ptr)) {
    let path = CString::new(path).unwrap();
    unsafe {
        let handle = dlopen(path.as_ptr(), 2); // RTLD_NOW
        assert!(!handle.is_null(), "{path:?}");
        let symbol = dlsym(handle, name.as_ptr());
        assert!(!symbol.is_null(), "{name:?}");
        run(symbol);
        assert_eq!(dlclose(handle), 0);
    }
}

struct Session;

impl Session {
    fn new() -> Self {
        env::set_var(
            "BPFTIME_GLOBAL_SHM_NAME",
            format!("bpftime-preload-{}", process::id()),
        );
        unsafe {
            bpftime_initialize_global_shm(0);
            assert!(bpftime_global_shm_is_initialized());
        }
        Self
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe {
            bpftime_destroy_global_shm();
            bpftime_remove_global_shm();
        }
    }
}

fn preloaded(exe: &str) -> Command {
    let mut cmd = Command::new(exe);
    cmd.env("LD_PRELOAD", PRELOAD)
        .env_remove(DENY)
        .env_remove(ALLOW)
        .env_remove("BPFTIME_USED")
        .env_remove("BPFTIME_ENABLE_AGENT_IPC");
    cmd
}

#[test]
fn process_filter_shell() {
    fn drain() -> usize {
        let mut logs = [const {
            LogRecord {
                level: 0,
                len: 0,
                data: [0; 1008],
            }
        }; 64];
        unsafe { bpftime_shm_log_ring_drain(logs.as_mut_ptr(), logs.len()) }
    }
    let _session = Session::new();
    drain();
    for filter in [
        None,
        Some((DENY, "sh")),
        Some((ALLOW, "definitely-not-a-shell")),
    ] {
        let log = env::temp_dir().join(format!("bpftime-filter-{}.log", process::id()));
        let mut shell = preloaded("/bin/sh");
        if let Some((key, val)) = filter {
            shell.env(key, val);
        }
        let output = shell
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
    extern "C" fn original(
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
    ) -> i64 {
        0
    }
    let exe = env::current_exe().unwrap();
    env::set_var(DENY, exe.file_name().unwrap());
    env::remove_var(ALLOW);
    with_symbol(
        PRELOAD,
        c"_bpftime__setup_syscall_trace_callback",
        |symbol| {
            let setup: unsafe extern "C" fn(&mut Ptr) = unsafe { std::mem::transmute(symbol) };
            let mut hook = original as Ptr;
            unsafe { setup(&mut hook) };
            assert_eq!(hook, original as Ptr);
        },
    );
    env::remove_var(DENY);
}
