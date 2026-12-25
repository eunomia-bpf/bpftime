// SPDX-License-Identifier: MIT
//! Frida library injection and GLib main-context dispatch for `attach`, `trace`, and static `load`.
use super::*;
use bpftimetool::ffi::{frida_inject, frida_with, kill_pid};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "static_loader.rs"]
pub mod static_loader;

// Dispatch `run` onto Frida's GLib main thread so ptrace ownership stays on one thread.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn on_main_thread<T: Send + 'static>(run: impl FnOnce() -> T + Send + 'static) -> T {
    static JOB: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>> = std::sync::Mutex::new(None);
    extern "C" fn invoke(_: bpftimetool::ffi::Ptr) -> i32 {
        if let Some(job) = JOB.lock().unwrap().take() {
            job();
        }
        0
    }
    frida_with(|| {
        let (tx, rx) = std::sync::mpsc::channel();
        *JOB.lock().unwrap() = Some(Box::new(move || _ = tx.send(run())));
        bpftimetool::ffi::frida_invoke(invoke);
        rx.recv().unwrap()
    })
}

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
    let hit = |(tid, l): (i32, Vec<u8>)| {
        let w = std::str::from_utf8(&l).ok()?.split_whitespace().next()?;
        blk.contains(&w.parse().ok()?).then_some(tid)
    };
    proc_ids(format!("/proc/{pid}/task"), "syscall")
        .find_map(hit)
        .unwrap_or(pid)
}

pub(crate) fn attach(pid: i32, path: &Path, arg: &OsStr) -> CliResult<()> {
    log!(LOG_INFO, "Injecting to {pid}");
    let b = path.as_os_str().as_bytes();
    let res = frida_with(|| {
        #[cfg(target_os = "linux")]
        {
            let h = format!("{}:", b.len());
            let req = CString::new([h.as_bytes(), b, arg.as_bytes()].concat()).unwrap();
            let (tid, bs, ent) = (
                wait_thread(pid),
                bootstrap_bytes(),
                c"bpftime_frida_bootstrap",
            );
            let go = |id| frida_inject(false, id, bs, ent, &req);
            match go(tid) {
                Err(_) if tid != pid && kill_pid(pid, 0) == 0 => go(pid),
                r => r,
            }
        }
        #[cfg(target_os = "macos")]
        {
            let (d, l) = (
                CString::new(arg.as_bytes()).unwrap(),
                CString::new(b).unwrap(),
            );
            frida_inject(false, pid, l.to_bytes_with_nul(), c"bpftime_agent_main", &d)
        }
    });
    let id = res.map_err(|e| format!("Failed to inject: {e}"))?;
    log!(LOG_INFO, "Successfully injected. ID: {id}");
    Ok(())
}
