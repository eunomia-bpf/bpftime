// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Frida library injection and GLib main-context dispatch for `attach`, `trace`, and static `load`.
use super::*;
use bpftimetool::ffi::{frida_inject, frida_with};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "static_loader.rs"]
pub mod static_loader;

#[cfg(target_os = "linux")]
pub(crate) fn bootstrap_bytes() -> &'static [u8] {
    include_bytes!(env!("BPFTIME_FRIDA_BOOTSTRAP"))
}

// Prefer a worker in a blocking system call to avoid malloc contention (#860).
#[cfg(target_os = "linux")]
fn wait_thread(pid: i32) -> i32 {
    const BLOCKING: &str = "ppoll pselect6 nanosleep clock_nanosleep epoll_pwait accept4 wait4 rt_sigsuspend epoll_pwait2 poll select pause epoll_wait accept";
    let hit = |(tid, line): (i32, Vec<u8>)| {
        let tok = std::str::from_utf8(&line).ok()?.split_whitespace().next()?;
        let nr = tok.parse().ok()?;
        let has = |nm: &str| bpftime_runtime::maps::syscall_nr(nm.as_bytes()) == Some(nr);
        BLOCKING.split_whitespace().any(has).then_some(tid)
    };
    proc_ids(format!("/proc/{pid}/task"), "syscall")
        .find_map(hit)
        .unwrap_or(pid)
}

pub(crate) fn attach(pid: i32, path: &Path, arg: impl AsRef<OsStr>) -> CliResult<()> {
    log!(LOG_INFO, "Injecting to {pid}");
    let (bytes, arg) = (path.as_os_str().as_bytes(), arg.as_ref());
    let res = frida_with(|| {
        #[cfg(target_os = "linux")]
        {
            let hdr = format!("{}:", bytes.len());
            let req = CString::new([hdr.as_bytes(), bytes, arg.as_bytes()].concat())
                .map_err(|_| "bad arg")?;
            let (tid, blob) = (wait_thread(pid), bootstrap_bytes());
            let inject = |target| frida_inject(target, blob, &req, false);
            match inject(tid) {
                Err(_) if tid != pid && kill_pid(pid, 0) == 0 => inject(pid),
                outcome => outcome,
            }
        }
        #[cfg(target_os = "macos")]
        {
            let file = CString::new(bytes).map_err(|_| "bad path")?;
            let data = CString::new(arg.as_bytes()).map_err(|_| "bad arg")?;
            frida_inject(pid, file.to_bytes_with_nul(), &data, false)
        }
    });
    let id = res.map_err(|err| format!("Failed to inject: {err}"))?;
    log!(LOG_INFO, "Successfully injected. ID: {id}");
    Ok(())
}
