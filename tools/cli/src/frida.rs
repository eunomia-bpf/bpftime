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
    let blk: &[i32] = match env::consts::ARCH {
        "x86_64" => &[
            271, 270, 35, 230, 281, 288, 61, 130, 441, 7, 23, 34, 232, 43,
        ],
        "aarch64" => &[73, 72, 101, 115, 22, 242, 260, 133, 441],
        _ => return pid,
    };
    let hit = |(tid, line): (i32, Vec<u8>)| {
        let word = std::str::from_utf8(&line).ok()?.split_whitespace().next()?;
        blk.contains(&word.parse().ok()?).then_some(tid)
    };
    let mut tasks = proc_ids(format!("/proc/{pid}/task"), "syscall");
    tasks.find_map(hit).unwrap_or(pid)
}

pub(crate) fn attach(pid: i32, path: &Path, arg: impl AsRef<OsStr>) -> CliResult<()> {
    log!(LOG_INFO, "Injecting to {pid}");
    let (bytes, arg) = (path.as_os_str().as_bytes(), arg.as_ref());
    let res = frida_with(|| {
        #[cfg(target_os = "linux")]
        {
            let hdr = format!("{}:", bytes.len());
            let req = CString::new([hdr.as_bytes(), bytes, arg.as_bytes()].concat()).unwrap();
            let (tid, blob) = (wait_thread(pid), bootstrap_bytes());
            let inject = |target| frida_inject(target, blob, &req, false);
            match inject(tid) {
                Err(_) if tid != pid && kill_pid(pid, 0) == 0 => inject(pid),
                outcome => outcome,
            }
        }
        #[cfg(target_os = "macos")]
        frida_inject(
            pid,
            CString::new(bytes).unwrap().to_bytes_with_nul(),
            &CString::new(arg.as_bytes()).unwrap(),
            false,
        )
    });
    let id = res.map_err(|err| format!("Failed to inject: {err}"))?;
    log!(LOG_INFO, "Successfully injected. ID: {id}");
    Ok(())
}
