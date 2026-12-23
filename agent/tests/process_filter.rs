// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
#![cfg(target_os = "linux")]

use bpftime_runtime::*;
use std::{env, ffi::c_char, fs, os::unix::process::CommandExt, process::Command};

extern "C" {
    fn dlsym(handle: *mut (), name: *const c_char) -> *mut ();
    fn __errno_location() -> *mut i32;
}

struct Session(std::path::PathBuf);
impl Drop for Session {
    fn drop(&mut self) {
        unsafe {
            bpftime_destroy_global_shm();
            bpftime_remove_global_shm();
        }
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn process_filter() {
    // Re-exec this test through the symlink so the child can inspect admission.
    if let Ok(expected) = env::var("BPFTIME_TEST_ADMITTED") {
        assert_eq!(env::var("BPFTIME_USED").as_deref().unwrap_or("0"), expected);
        if expected == "0" {
            // Repeat the rejected admission with a known host errno.
            unsafe {
                let entry = dlsym(std::ptr::null_mut(), c"bpftime_agent_main".as_ptr());
                assert!(!entry.is_null());
                let start: unsafe extern "C" fn(*const c_char, &mut i32) =
                    std::mem::transmute(entry);
                let mut resident = -1;
                let errno = __errno_location();
                *errno = 42;
                start(c"".as_ptr(), &mut resident);
                assert_eq!((*errno, resident), (42, 0));
            }
        }
        return;
    }

    // Integration tests don't build the cdylib. Keep the fixture separate
    // from any existing build with a different feature set.
    let target = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let mut build = Command::new(env!("CARGO"));
    build.args(["build", "--lib", "--quiet", "--locked", "--offline"]);
    if cfg!(feature = "preload") {
        build.args(["--features", "preload"]);
    }
    build.arg("--target-dir").arg(target);
    assert!(build.status().unwrap().success());
    let preload = target.join("debug/libbpftime-agent.so");
    let exe = env::current_exe().unwrap();
    let resolved = exe.file_name().unwrap().to_str().unwrap();
    let name = format!("bpftime-filter-{}", std::process::id());
    let dir = env::temp_dir().join(&name);
    fs::create_dir(&dir).unwrap();
    let link = dir.join("python3");
    std::os::unix::fs::symlink(&exe, &link).unwrap();
    let invoked = link.to_str().unwrap();
    env::set_var("BPFTIME_GLOBAL_SHM_NAME", name);
    let _session = Session(dir);
    unsafe {
        bpftime_initialize_global_shm(0);
        assert!(bpftime_global_shm_is_initialized());
    }
    for (argv, allow, deny, expected) in [
        (invoked, "python3", "", "1"),
        (invoked, resolved, "", "1"),
        (invoked, "python3.10", "", "0"),
        (invoked, "python3", resolved, "0"),
        ("custom", "custom", "", "1"),
        ("custom", "python3", "", "0"),
        ("custom", resolved, "custom", "0"),
    ] {
        let output = Command::new(&link)
            .arg0(argv)
            .env("LD_PRELOAD", &preload)
            .env_remove("BPFTIME_USED")
            .env_remove("BPFTIME_ENABLE_AGENT_IPC")
            .env("BPFTIME_AGENT_ALLOW_PROCESS", allow)
            .env("BPFTIME_AGENT_DENY_PROCESS", deny)
            .env("BPFTIME_TEST_ADMITTED", expected)
            .output()
            .unwrap();
        assert!(output.status.success(), "{argv} {allow} {deny}: {output:?}");
    }
}
