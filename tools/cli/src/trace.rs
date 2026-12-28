// SPDX-License-Identifier: MIT
//! Live process attachment (`trace`), injector-based `detach`, and CUDA PTX extraction.

use super::*;
#[cfg(target_os = "linux")]
use bpftime_runtime::{live_pids, with_pid_slots};

fn detach_one(pid: i32, agent: &Path, ctx: &str) -> i32 {
    let Err(err) = attach(pid, agent, "detach") else {
        return 0;
    };
    log!(LOG_WARN, "{ctx} (pid={pid}): {err}");
    1
}

pub(crate) fn detach(agent: &Path) -> i32 {
    return_if!(bpftimetool::open_shm(false).is_err(), 0);
    #[cfg(target_os = "linux")]
    match with_pid_slots(false, |slots| live_pids(slots).collect::<Vec<_>>()) {
        None => 1,
        Some(pids) if pids.is_empty() => {
            log!(LOG_INFO, "No attached process found.");
            0
        }
        Some(pids) => pids.into_iter().fold(0, |acc, pid| {
            acc.max(detach_one(pid, agent, "Unable to detach"))
        }),
    }
    #[cfg(target_os = "macos")]
    {
        let _ = agent;
        log!(LOG_WARN, "Agent detach is supported on Linux only.");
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
    for (id, line) in proc_ids("/proc", "comm").filter(|_| cfg!(target_os = "linux")) {
        if line.split(|&ch| ch == b'\n').next() == Some(comm.as_bytes()) {
            found.push(id);
        }
    }
    let qry = format!("--pidof {}", comm.to_string_lossy());
    match found.as_slice() {
        [] => Err(format!("trace: no process matched {qry}")),
        [id] => {
            log!(LOG_INFO, "Resolved {qry} -> pid {id}");
            Ok(*id)
        }
        pids => {
            pids.iter().for_each(|id| log!(LOG_ERR, "matched pid={id}"));
            let num = pids.len();
            let msg = format!("trace: {qry} matched {num} processes, specify --pid instead");
            Err(msg)
        }
    }
}

pub(crate) fn run(pid: i32, keep: bool, agent: &Path, server: PathBuf, mut cmd: Command) -> Exit {
    let data = "force_reinit=1";
    #[cfg(target_os = "linux")]
    let shm = bpftimetool::shm_path().map_err(str::to_owned)?;
    #[cfg(target_os = "linux")]
    let _ids = linux::owner(pid, &mut cmd, &shm);
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    let (ref data, _dir) = {
        let dir = cuda::extract(pid, _ids);
        let suf = match &dir {
            Some(tmp) => format!("cuda_late_ptx_dir={}", tmp.0.display()),
            None => "cuda_disable_cuobjdump=1".into(),
        };
        (format!("{data};{suf}"), dir)
    };
    let (sd, ad) = (server.display(), agent.display());
    log!(LOG_INFO, "trace: server `{sd}` agent `{ad}`");
    let ev = [("LD_PRELOAD", server.into()), ("AGENT_SO", "".into())];
    spawn_setup(&mut cmd, merge_env(inherited(), &ev), keep, 0);
    let (child, _guard) = spawn(&mut cmd).map_err(|err| format!("trace: spawn failed: {err}"))?;
    log!(LOG_INFO, "trace: loader pid={}", child.id());
    #[cfg(target_os = "macos")]
    {
        let (res, mut ch) = (attach(pid, agent, data), child);
        _ = ch.wait();
        res.map(|_| 0)
    }
    #[cfg(target_os = "linux")]
    linux::follow(pid, agent, child, &shm, data)
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::{io::Read, os::unix::fs::chown, sync::atomic::AtomicBool, time::Duration};

    // Drop loader privileges to match target uid/gid when trace runs as root.
    pub(super) fn owner(pid: i32, cmd: &mut Command, path: &Path) -> Option<(u32, u32)> {
        return_if!(bpftime_runtime::linux::euid() != 0, None);
        let st = fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default();
        let col = |key| -> Option<u32> {
            let line = st.lines().find_map(|it| it.strip_prefix(key))?;
            let id = line.split_whitespace().next()?.parse().ok()?;
            (id != u32::MAX).then_some(id)
        };
        let (Some(uid), Some(gid)) = (col("Uid:"), col("Gid:")) else {
            let msg = "trace: unable to resolve target uid/gid; running as root";
            log!(LOG_WARN, "{msg}");
            return None;
        };
        log!(LOG_INFO, "trace: loader uid={uid}, gid={gid}");
        if let Ok(md) = path.metadata() {
            if (md.uid(), md.gid()) != (uid, gid) {
                _ = chown(path, Some(uid), Some(gid));
            }
            if md.mode() & 0o777 != 0o600 {
                _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
            }
        }
        // Command clears supplementary groups before dropping uid.
        cmd.uid(uid).gid(gid);
        Some((uid, gid))
    }

    static INTERRUPTED: AtomicBool = AtomicBool::new(false);
    extern "C" fn interrupt(_: i32) {
        INTERRUPTED.store(true, Relaxed);
    }

    pub(super) fn follow(pid: i32, agent: &Path, mut child: Child, shm: &Path, data: &str) -> Exit {
        // Header.magic (offset 0) is stored last with Release when startup finishes.
        let ready = || {
            let mut magic = [0u8; 8];
            let ok = fs::File::open(shm).and_then(|mut fh| fh.read_exact(&mut magic));
            ok.is_ok() && u64::from_ne_bytes(magic) != 0
        };
        let mut up = || {
            let live = matches!(child.try_wait(), Ok(None));
            if !live {
                CHILD.store(0, Relaxed);
            }
            live
        };
        on_signals(&[2, 15], interrupt);
        for _ in 0..60 {
            if !up() || ready() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let att = attach(pid, agent, data);
        // The target must release CUDA IPC buffers before stopping the loader.
        while !INTERRUPTED.load(Relaxed) && up() {
            std::thread::sleep(Duration::from_millis(20));
        }
        let res = att.map(|_| detach_one(pid, agent, "trace: agent detach failed"));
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

    fn extractor() -> PathBuf {
        let get = |key| env::var_os(key).filter(|val| !val.is_empty());
        let ok = |val: &OsString| !val.as_bytes().contains(&b'/') || Path::new(val).exists();
        if let Some(val) = get("BPFTIME_CUOBJDUMP").filter(ok) {
            return val.into();
        }
        let roots = "BPFTIME_CUDA_ROOT CUDA_HOME CUDA_PATH LLVMBPF_CUDA_PATH CUDAToolkit_ROOT";
        let local = dir_entries(Path::new("/usr/local")).filter_map(|ent| {
            let nm = ent.file_name();
            (nm == "cuda" || nm.as_bytes().starts_with(b"cuda-")).then(|| ent.path())
        });
        roots
            .split_whitespace()
            .filter_map(|key| get(key).map(PathBuf::from))
            .chain(local)
            .map(|dir| dir.join("bin/cuobjdump"))
            .find(|bin| bin.exists())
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
        let me = std::process::id();
        let dir = (0..64u32).find_map(|idx| {
            let path = PathBuf::from(format!("/tmp/bpftime-late-ptx.{me}-{idx}"));
            let ok = fs::DirBuilder::new().mode(0o700).create(&path).is_ok();
            ok.then_some(Directory(path))
        })?;
        if let Some((uid, gid)) = ids {
            chown(&dir.0, Some(uid), Some(gid)).ok()?;
        }
        let ext = extractor();
        let ok = |ent: &fs::DirEntry| {
            let nm = ent.file_name();
            nm != ".ptx" && nm.as_bytes().ends_with(b".ptx") && ent.path().is_file()
        };
        let ptx = || dir_entries(&dir.0).filter(ok);
        let extra = argv.split(|&ch| ch == 0).filter_map(|arg| {
            let path = Path::new(OsStr::from_bytes(arg));
            (!arg.starts_with(b"-") && path != exe && path.is_file()).then_some(path)
        });
        for path in std::iter::once(exe.as_path()).chain(extra) {
            ptx().for_each(|fh| _ = fs::remove_file(fh.path()));
            let mut cmd = Command::new("/bin/sh");
            cmd.args(["-c", r#"umask 077 && exec "$@""#, "sh"]);
            cmd.arg(&ext).args(["--extract-ptx", "all"]).arg(path);
            cmd.current_dir(&dir.0).env("LD_PRELOAD", "");
            let ok = cmd.status().is_ok_and(|st| st.success());
            let cnt = if ok { ptx().count() } else { 0 };
            if cnt > 0 {
                let disp = dir.0.display();
                log!(LOG_INFO, "trace: extracted {cnt} PTX file(s) to {disp}");
                return Some(dir);
            }
        }
        None
    }
}
