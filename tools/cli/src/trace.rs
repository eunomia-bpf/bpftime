// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Live process attachment (`trace`), injector-based `detach`, and CUDA PTX extraction.

use super::*;
#[cfg(target_os = "linux")]
use bpftime_runtime::{live_pids, with_pid_slots};

#[cfg(target_os = "linux")]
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
            Some(tmp) => format!("cuda_late_ptx_dir={}", tmp.display()),
            None => "cuda_disable_cuobjdump=1".into(),
        };
        (format!("{data};{suf}"), dir)
    };
    let (sd, ad) = (server.display(), agent.display());
    log!(LOG_INFO, "trace: server `{sd}` agent `{ad}`");
    let ev = [("LD_PRELOAD", server.into()), ("AGENT_SO", "".into())];
    spawn_setup(&mut cmd, merge_env(inherited(), &ev), keep, 0);
    let child = spawn(&mut cmd).map_err(|err| format!("trace: spawn failed: {err}"))?;
    log!(LOG_INFO, "trace: loader pid={}", child.id());
    #[cfg(target_os = "macos")]
    {
        let (res, mut child) = (attach(pid, agent, data), child);
        _ = child.wait();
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

    pub(super) fn follow(pid: i32, agent: &Path, mut child: Guard, shm: &Path, data: &str) -> Exit {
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
        for sig in [2, 15] {
            let _ = set_signal(sig, false, Some(interrupt));
        }
        let mut ticks = 0..60;
        while ticks.next().is_some() && up() && !ready() {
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
        }
        res
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
pub(crate) mod cuda {
    // Extract PTX from a CUDA executable into a private temporary directory.
    use super::*;
    use std::os::unix::fs::{chown, DirBuilderExt};

    fn extract_from<'a>(
        prefix: &str,
        owner: Option<(u32, u32)>,
        paths: impl IntoIterator<Item = &'a Path>,
    ) -> Option<DropGuard<PathBuf, fn(PathBuf)>> {
        let pid = std::process::id();
        let dir = (0..64u32).find_map(|index| {
            let path = PathBuf::from(format!("/tmp/bpftime-{prefix}.{pid}-{index}"));
            let created = fs::DirBuilder::new().mode(0o700).create(&path).is_ok();
            created
                .then(|| DropGuard::new(path, (|tmp| _ = fs::remove_dir_all(tmp)) as fn(PathBuf)))
        })?;
        if let Some((uid, gid)) = owner {
            chown(&*dir, Some(uid), Some(gid)).ok()?;
        }
        let binary = bpftimetool::cuda_patch::cuobjdump_path();
        let ptx = || {
            dir_entries(&dir).filter(|entry| {
                let name = entry.file_name();
                name != ".ptx" && name.as_bytes().ends_with(b".ptx") && entry.path().is_file()
            })
        };
        for path in paths {
            ptx().for_each(|entry| _ = fs::remove_file(entry.path()));
            let mut cmd = Command::new("/bin/sh");
            cmd.args(["-c", r#"umask 077 && exec "$@""#, "sh"]);
            cmd.arg(&binary).args(["--extract-ptx", "all"]).arg(path);
            cmd.current_dir(&*dir).env_remove("LD_PRELOAD");
            let ok = cmd.status().is_ok_and(|status| status.success());
            let count = if ok { ptx().count() } else { 0 };
            if count > 0 {
                let disp = dir.display();
                log!(LOG_INFO, "cuda: extracted {count} PTX file(s) to {disp}");
                return Some(dir);
            }
        }
        None
    }

    pub(crate) fn extract_executable(executable: &Path) -> Option<DropGuard<PathBuf, fn(PathBuf)>> {
        extract_from("start-ptx", None, std::iter::once(executable))
    }

    // Extract PTX from a running CUDA process into a private directory for late attach.
    pub fn extract(pid: i32, ids: Option<(u32, u32)>) -> Option<DropGuard<PathBuf, fn(PathBuf)>> {
        let executable = fs::read_link(format!("/proc/{pid}/exe")).ok()?;
        let argv = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
        let extra = argv.split(|&byte| byte == 0).filter_map(|arg| {
            let path = Path::new(OsStr::from_bytes(arg));
            (!arg.starts_with(b"-") && path != executable && path.is_file()).then_some(path)
        });
        extract_from(
            "late-ptx",
            ids,
            std::iter::once(executable.as_path()).chain(extra),
        )
    }
}
