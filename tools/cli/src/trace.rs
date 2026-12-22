// SPDX-License-Identifier: MIT
use super::*;
use bpftime_runtime::*;
#[cfg(any(target_os = "linux", test))]
use std::os::unix::net::UnixStream;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux::*;

pub fn detach() -> i32 {
    unsafe {
        bpftime_initialize_global_shm(1); // SHM_OPEN_ONLY
        if !bpftime_global_shm_is_initialized() {
            return 0;
        }
        #[cfg(target_os = "linux")]
        return pid_slots(false).map_or(1, detach_all);
    }
    #[cfg(target_os = "macos")]
    {
        log!("warning", "Agent IPC detach is supported on Linux only.");
        1
    }
}

#[forbid(unsafe_code)]
pub fn target(pid: i32, comm: &OsStr) -> Exit {
    if comm.is_empty() {
        return (pid > 0)
            .then_some(pid)
            .ok_or_else(|| "trace: you must specify either --pid <PID> or --pidof <COMM>".into());
    }
    if pid > 0 {
        return Err("trace: --pid and --pidof are mutually exclusive".into());
    }
    let matches: Vec<i32> = entries("/proc")
        .filter(|_| cfg!(target_os = "linux"))
        .filter_map(|e| {
            let pid = e.file_name().to_str()?.parse().ok()?;
            let name = fs::read(e.path().join("comm")).ok()?;
            (name.split(|&c| c == b'\n').next()? == comm.as_bytes()).then_some(pid)
        })
        .collect();
    let name = comm.to_string_lossy();
    match matches.as_slice() {
        [] => Err(format!("trace: no process matched --pidof {name}")),
        [pid] => {
            log!("info", "Resolved --pidof {name} -> pid {pid}");
            Ok(*pid)
        }
        many => {
            for p in many {
                log!("error", "matched pid={p}")
            }
            let count = many.len();
            Err(format!(
                "trace: --pidof {name} matched {count} processes, please specify --pid instead"
            ))
        }
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
mod cuda;

#[forbid(unsafe_code)]
pub fn run(pid: i32, agent: &Path, server: &Path, mut cmd: Command) -> Exit {
    #[cfg(target_os = "linux")]
    let shm = shm_path()?;
    #[cfg(target_os = "linux")]
    let _ids = owner(pid, &mut cmd, &shm);
    let data = "force_reinit=1";
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    let (ref data, _dir) = cuda::prepare(pid, _ids, data);
    log!("info", "trace: using syscall-server `{}`", server.display());
    log!("info", "trace: using agent `{}`", agent.display());
    let vars = [("LD_PRELOAD", server.into()), ("AGENT_SO", "".into())];
    child_env(&mut cmd, inherited(), &vars);
    let child =
        spawn(&mut cmd).map_err(|e| format!("trace: Failed to spawn loader process: {e}"))?;
    log!("info", "trace: loader pid={}", child.id());
    #[cfg(target_os = "macos")]
    let rc = {
        let result = attach(pid, agent, OsStr::new(data));
        let mut child = child;
        let _ = child.wait();
        result.map(|_| 0)
    };
    #[cfg(target_os = "linux")]
    let rc = follow(pid, agent, child, &shm, data);
    CHILD.store(0, Relaxed);
    rc
}

#[cfg(any(target_os = "linux", test))]
fn send_request(mut socket: &UnixStream, data: &[u8]) -> io::Result<()> {
    socket.write_all(data)?;
    socket.shutdown(std::net::Shutdown::Write)
}

#[cfg(test)]
mod tests;
