// SPDX-License-Identifier: MIT
use super::*;
use bpftime_runtime::*;
#[cfg(any(target_os = "linux", test))]
use std::os::unix::net::UnixStream;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux::*;

#[allow(unsafe_code)]
pub(crate) fn detach() -> i32 {
    unsafe { bpftime_initialize_global_shm(1) }; // SHM_OPEN_ONLY
    return_if!(!bpftime_global_shm_is_initialized(), 0);
    #[cfg(target_os = "linux")]
    return unsafe { pid_slots(false) }.map_or(1, detach_all);
    #[cfg(target_os = "macos")]
    {
        log!("warning", "Agent IPC detach is supported on Linux only.");
        1
    }
}

pub(crate) fn target(pid: i32, comm: &OsStr) -> Exit {
    match (pid > 0, comm.is_empty()) {
        (true, true) => return Ok(pid),
        (true, false) => return Err("trace: --pid and --pidof are mutually exclusive".into()),
        (false, true) => {
            return Err("trace: you must specify either --pid <PID> or --pidof <COMM>".into())
        }
        _ => {}
    }
    let mut matches = Vec::new();
    for (pid, line) in proc_ids("/proc", "comm").filter(|_| cfg!(target_os = "linux")) {
        if line.split(|&b| b == b'\n').next() == Some(comm.as_bytes()) {
            matches.push(pid);
        }
    }
    let query = format!("--pidof {}", comm.to_string_lossy());
    let count = matches.len();
    if matches.is_empty() {
        return Err(format!("trace: no process matched {query}"));
    }
    if let [pid] = matches.as_slice() {
        log!("info", "Resolved {query} -> pid {pid}");
        return Ok(*pid);
    }
    for p in matches {
        log!("error", "matched pid={p}")
    }
    Err(format!(
        "trace: {query} matched {count} processes, please specify --pid instead"
    ))
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
mod cuda;

pub(crate) fn run(pid: i32, agent: &Path, server: PathBuf, mut cmd: Command) -> Exit {
    let data = "force_reinit=1";
    #[cfg(target_os = "linux")]
    let shm = shm_path()?;
    #[cfg(target_os = "linux")]
    let _ids = owner(pid, &mut cmd, &shm);
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    let (ref data, _dir) = cuda::prepare(pid, _ids, data);
    log!("info", "trace: using syscall-server `{}`", server.display());
    log!("info", "trace: using agent `{}`", agent.display());
    child_env(&mut cmd, inherited(), &preload(server, PathBuf::new()));
    let (child, _forward) =
        spawn(&mut cmd).map_err(|e| format!("trace: Failed to spawn loader process: {e}"))?;
    log!("info", "trace: loader pid={}", child.id());
    #[cfg(target_os = "macos")]
    {
        let result = attach(pid, agent, OsStr::new(data));
        let mut child = child;
        let _ = child.wait();
        result.map(|_| 0)
    }
    #[cfg(target_os = "linux")]
    follow(pid, agent, child, &shm, data)
}

#[cfg(any(target_os = "linux", test))]
fn send_request(mut socket: &UnixStream, data: &[u8]) -> io::Result<()> {
    socket.write_all(data)?;
    socket.shutdown(std::net::Shutdown::Write)
}

#[cfg(test)]
mod tests;
