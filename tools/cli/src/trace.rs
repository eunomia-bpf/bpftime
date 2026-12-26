// SPDX-License-Identifier: MIT
//! Live process attachment (`trace`), Linux agent IPC, CUDA PTX extraction, and `detach`.

use super::*;
use bpftime_runtime::return_if;
#[cfg(any(target_os = "linux", test))]
use std::os::unix::net::UnixStream;

pub(crate) fn detach() -> i32 {
    return_if!(bpftimetool::open_shm(false).is_err(), 0);
    #[cfg(target_os = "linux")]
    match bpftimetool::ffi::shm_pids(false) {
        None => 1,
        Some(xs) if xs.is_empty() => {
            log!(LOG_INFO, "No attached process found.");
            0
        }
        Some(xs) => {
            let mut rc = 0;
            for p in xs {
                rc = rc.max(linux::detach_one(p, "Unable to detach via IPC"));
            }
            rc
        }
    }
    #[cfg(target_os = "macos")]
    {
        log!(LOG_WARN, "Agent IPC detach is supported on Linux only.");
        1
    }
}

pub(crate) fn target(pid: i32, comm: &OsStr) -> Exit {
    match (pid > 0, comm.is_empty()) {
        (true, true) => return Ok(pid),
        (true, false) => return Err("trace: --pid and --pidof are mutually exclusive".into()),
        (false, true) => return Err("trace: specify either --pid <PID> or --pidof <COMM>".into()),
        _ => {}
    }
    let mut found = Vec::new();
    if cfg!(target_os = "linux") {
        for (id, l) in proc_ids("/proc", "comm") {
            if l.split(|&b| b == b'\n').next() == Some(comm.as_bytes()) {
                found.push(id);
            }
        }
    }
    let q = format!("--pidof {}", comm.to_string_lossy());
    match found.as_slice() {
        [] => Err(format!("trace: no process matched {q}")),
        [id] => {
            log!(LOG_INFO, "Resolved {q} -> pid {id}");
            Ok(*id)
        }
        xs => {
            xs.iter().for_each(|id| log!(LOG_ERR, "matched pid={id}"));
            let n = xs.len();
            Err(format!(
                "trace: {q} matched {n} processes, specify --pid instead"
            ))
        }
    }
}

pub(crate) fn run(pid: i32, keep: bool, agent: &Path, server: PathBuf, mut cmd: Command) -> Exit {
    let data = "force_reinit=1";
    #[cfg(target_os = "linux")]
    let (shm, _ids) = {
        let s = bpftimetool::shm_path().map_err(str::to_owned)?;
        let ids = linux::owner(pid, &mut cmd, &s);
        (s, ids)
    };
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    let (ref data, _dir) = {
        let d = cuda::extract(pid, _ids);
        let p = d
            .as_ref()
            .map(|t| format!("cuda_late_ptx_dir={}", t.0.display()));
        let suf = p.as_deref().unwrap_or("cuda_disable_cuobjdump=1");
        (format!("{data};{suf}"), d)
    };
    let (sd, ad) = (server.display(), agent.display());
    log!(LOG_INFO, "trace: server `{sd}` agent `{ad}`");
    let ev = [("LD_PRELOAD", server.into()), ("AGENT_SO", "".into())];
    child_env(&mut cmd, keep, inherited(), &ev);
    let (child, _g) = spawn(&mut cmd).map_err(|e| format!("trace: spawn failed: {e}"))?;
    log!(LOG_INFO, "trace: loader pid={}", child.id());
    #[cfg(target_os = "macos")]
    {
        let (r, mut c) = (attach(pid, agent, OsStr::new(data)), child);
        _ = c.wait();
        r.map(|_| 0)
    }
    #[cfg(target_os = "linux")]
    linux::follow(pid, agent, child, &shm, data)
}

#[cfg(any(target_os = "linux", test))]
fn send_request(mut socket: &UnixStream, data: &[u8]) -> io::Result<()> {
    socket.write_all(data)?;
    socket.shutdown(std::net::Shutdown::Write)
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::io::Read;
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::{fs::chown, net::SocketAddr};
    use std::{sync::atomic::AtomicBool, time::Duration};

    // Keep IPC requests and replies bounded so a stalled peer cannot hang trace.
    pub(super) fn configure_socket(socket: &UnixStream) -> io::Result<()> {
        let t = Some(Duration::from_secs(10));
        socket.set_write_timeout(t)?;
        socket.set_read_timeout(t)
    }

    // Abstract Linux socket name avoids filesystem cleanup and path limits.
    fn request(pid: i32, msg: &str) -> CliResult<()> {
        let go = || -> io::Result<Vec<u8>> {
            let a = SocketAddr::from_abstract_name(format!("bpftime-agent-{pid}"))?;
            let s = UnixStream::connect_addr(&a)?;
            configure_socket(&s)?;
            send_request(&s, msg.as_bytes())?;
            let mut out = Vec::new();
            s.take(64).read_to_end(&mut out)?;
            Ok(out)
        };
        match go() {
            Ok(b) if b.len() < 64 && b.starts_with(b"ok") => Ok(()),
            Ok(b) if b.len() < 64 => Err(String::from_utf8_lossy(&b).into_owned()),
            _ => Err(String::new()),
        }
    }

    pub(super) fn detach_one(pid: i32, ctx: &str) -> i32 {
        let Err(e) = request(pid, "detach") else {
            return 0;
        };
        log!(LOG_WARN, "{ctx} (pid={pid}): {e}");
        1
    }

    // Drop loader privileges to match target uid/gid when trace runs as root.
    pub(super) fn owner(pid: i32, cmd: &mut Command, path: &Path) -> Option<(u32, u32)> {
        return_if!(bpftimetool::ffi::euid() != 0, None);
        let st = fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default();
        let col = |k| -> Option<u32> {
            let l = st.lines().find_map(|l| l.strip_prefix(k))?;
            let w = l.split_whitespace().next()?;
            w.parse().ok().filter(|&v| v != u32::MAX)
        };
        let (Some(u), Some(g)) = (col("Uid:"), col("Gid:")) else {
            log!(
                LOG_WARN,
                "trace: unable to resolve target uid/gid; running as root"
            );
            return None;
        };
        log!(LOG_INFO, "trace: loader uid={u}, gid={g}");
        if let Ok(m) = path.metadata() {
            if (m.uid(), m.gid()) != (u, g) {
                _ = chown(path, Some(u), Some(g));
            }
            if m.mode() & 0o777 != 0o600 {
                _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
            }
        }
        // Command clears supplementary groups before dropping uid.
        cmd.uid(u).gid(g);
        Some((u, g))
    }

    static INTERRUPTED: AtomicBool = AtomicBool::new(false);
    extern "C" fn interrupt(_: i32) {
        INTERRUPTED.store(true, Relaxed);
    }

    pub(super) fn follow(pid: i32, agent: &Path, mut child: Child, shm: &Path, data: &str) -> Exit {
        // Header.magic (offset 0) is stored last with Release when startup finishes.
        let ready = || {
            let mut m = [0u8; 8];
            let ok = fs::File::open(shm)
                .and_then(|mut f| f.read_exact(&mut m))
                .is_ok();
            ok && u64::from_ne_bytes(m) != 0
        };
        let mut up = || match child.try_wait() {
            Ok(None) => true,
            _ => {
                CHILD.store(0, Relaxed);
                false
            }
        };
        for sig in [2, 15] {
            _ = set_signal(sig, interrupt as *const () as usize);
        }
        for _ in 0..60 {
            if !up() || ready() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let att = if request(pid, &format!("refresh {data}")).is_ok() {
            log!(LOG_INFO, "trace: refreshed existing agent via IPC");
            Ok(())
        } else {
            attach(pid, agent, OsStr::new(data))
        };
        // The target must release CUDA IPC buffers before stopping the loader.
        while !INTERRUPTED.load(Relaxed) && up() {
            std::thread::sleep(Duration::from_millis(20));
        }
        let res = att.map(|_| detach_one(pid, "trace: agent IPC detach failed"));
        if INTERRUPTED.load(Relaxed) && up() {
            kill_pid(child.id() as i32, 2);
            _ = child.wait();
            CHILD.store(0, Relaxed);
        }
        res
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
mod cuda {
    // Extract PTX from a running CUDA process into a private temporary directory for late attach.
    use super::*;
    use std::os::unix::fs::{chown, DirBuilderExt};

    fn entries(dir: &Path) -> impl Iterator<Item = fs::DirEntry> {
        fs::read_dir(dir).into_iter().flatten().flatten()
    }

    fn ptx_files(dir: &Path) -> impl Iterator<Item = fs::DirEntry> {
        entries(dir).filter(|e| e.file_name().as_bytes().ends_with(b".ptx") && e.path().is_file())
    }

    fn extractor() -> PathBuf {
        let get = |k: &str| var_os(k).filter(|v| !v.is_empty());
        if let Some(s) = get("BPFTIME_CUOBJDUMP") {
            if !s.as_bytes().contains(&b'/') || Path::new(&s).exists() {
                return s.into();
            }
        }
        let roots = "BPFTIME_CUDA_ROOT CUDA_HOME CUDA_PATH LLVMBPF_CUDA_PATH CUDAToolkit_ROOT";
        let local = entries(Path::new("/usr/local"))
            .filter(|e| e.file_name() == "cuda" || e.file_name().as_bytes().starts_with(b"cuda-"));
        roots
            .split_whitespace()
            .filter_map(get)
            .map(PathBuf::from)
            .chain(local.map(|e| e.path()))
            .map(|p| p.join("bin/cuobjdump"))
            .find(|p| p.exists())
            .unwrap_or_else(|| "cuobjdump".into())
    }

    pub struct Directory(pub PathBuf);
    impl Drop for Directory {
        fn drop(&mut self) {
            _ = fs::remove_dir_all(&self.0);
        }
    }

    pub fn extract(pid: i32, ids: Option<(u32, u32)>) -> Option<Directory> {
        let exe = fs::read_link(format!("/proc/{pid}/exe")).ok()?;
        let argv = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
        let mut files = vec![exe.clone()];
        for a in argv.split(|&b| b == 0).filter(|a| !a.starts_with(b"-")) {
            let p = Path::new(OsStr::from_bytes(a));
            if p != exe && p.is_file() {
                files.push(p.to_path_buf());
            }
        }
        let mut b = fs::DirBuilder::new();
        b.mode(0o700);
        let dir = (0..64u32).find_map(|i| {
            let p = PathBuf::from(format!("/tmp/bpftime-late-ptx.{}-{i}", std::process::id()));
            b.create(&p).ok().map(|()| Directory(p))
        })?;
        if let Some((u, g)) = ids {
            chown(&dir.0, Some(u), Some(g)).ok()?;
        }
        let ext = extractor();
        let ptx = || ptx_files(&dir.0).filter(|e| e.file_name() != ".ptx");
        for path in &files {
            ptx().for_each(|f| _ = fs::remove_file(f.path()));
            let mut c = Command::new("/bin/sh");
            c.args(["-c", r#"umask 077 && exec "$@""#, "sh"]).arg(&ext);
            c.args(["--extract-ptx", "all"]).arg(path);
            c.current_dir(&dir.0).env("LD_PRELOAD", "");
            let n = if c.status().is_ok_and(|s| s.success()) {
                ptx().count()
            } else {
                0
            };
            if n > 0 {
                let d = dir.0.display();
                log!(LOG_INFO, "trace: extracted {n} PTX file(s) to {d}");
                return Some(dir);
            }
        }
        None
    }
}

#[cfg(all(test, target_os = "linux"))]
use linux::configure_socket;
#[cfg(test)]
mod tests;
