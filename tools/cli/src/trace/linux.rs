// SPDX-License-Identifier: MIT
use super::*;
use std::{os::unix::fs::chown, time::Duration};

fn shm_name() -> OsString {
    var_os("BPFTIME_GLOBAL_SHM_NAME")
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "bpftime_maps_shm".into())
}

fn shm_path() -> PathBuf {
    OsString::from_iter([OsStr::new("/dev/shm/"), &shm_name()]).into()
}

unsafe extern "C" {
    safe fn socket(domain: i32, kind: i32, protocol: i32) -> i32;
    fn connect(fd: i32, addr: *const u8, len: u32) -> i32;
    safe fn geteuid() -> u32;
    fn mkdtemp(template: *mut c_char) -> *mut c_char;
    fn umask(mode: u32) -> u32;
}

pub(super) fn ipc_socket() -> io::Result<UnixStream> {
    // AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC. A successful call transfers ownership.
    let stream = match socket(1, 1 | 0x80000, 0) {
        ..0 => return Err(io::Error::last_os_error()),
        fd => unsafe { UnixStream::from_raw_fd(fd) },
    };
    let timeout = Some(Duration::from_secs(10));
    stream.set_write_timeout(timeout)?;
    stream.set_read_timeout(timeout)?;
    Ok(stream)
}

fn exchange(pid: i32, message: &str) -> io::Result<Vec<u8>> {
    use std::io::Read;
    let socket = ipc_socket()?;
    // Linux sockaddr_un: native family followed by the abstract name.
    let name = format!("\0bpftime-agent-{pid}");
    let addr = [&1u16.to_ne_bytes()[..], name.as_bytes()].concat();
    if unsafe { connect(socket.as_raw_fd(), addr.as_ptr(), addr.len() as u32) } != 0 {
        return Err(io::Error::last_os_error());
    }
    send_request(&socket, message.as_bytes())?;
    let mut reply = Vec::new();
    socket.take(64).read_to_end(&mut reply)?;
    Ok(reply)
}

fn request(pid: i32, message: &str) -> CliResult<()> {
    match exchange(pid, message) {
        Ok(bytes) if bytes.len() < 64 && bytes.starts_with(b"ok") => Ok(()),
        Ok(bytes) if bytes.len() < 64 => Err(String::from_utf8_lossy(&bytes).into_owned()),
        _ => Err(String::new()),
    }
}

fn detach_pid(pid: i32, context: &str) -> i32 {
    let result = request(pid, "detach").inspect_err(|e| log!("warning", "{context}: {e}"));
    i32::from(result.is_err())
}

fn owner(pid: i32, cmd: &mut Command) -> Option<(u32, u32)> {
    if geteuid() != 0 {
        return None;
    }
    let status = fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default();
    let id = |key: &str| {
        let line = status.lines().find_map(|l| l.strip_prefix(key))?;
        let v = line.split_whitespace().next()?.parse().ok()?;
        (v != u32::MAX).then_some(v)
    };
    let (Some(uid), Some(gid)) = (id("Uid:"), id("Gid:")) else {
        log!("warning", "trace: unable to resolve target uid/gid; loader will run as root (may break shm permissions)");
        return None;
    };
    log!("info", "trace: loader uid={uid}, gid={gid}");
    let path = shm_path();
    let warn = |op: &str, e: io::Error| log!("warning", "trace: {op} {}: {e}", path.display());
    if let Ok(m) = path.metadata() {
        if (m.uid(), m.gid()) != (uid, gid) {
            chown(&path, Some(uid), Some(gid)).unwrap_or_else(|e| warn("chown", e));
        }
        if m.mode() & 0o777 != 0o600 {
            let mode = fs::Permissions::from_mode(0o600);
            fs::set_permissions(&path, mode).unwrap_or_else(|e| warn("chmod", e));
        }
    }
    // Command clears supplementary groups before dropping uid.
    cmd.uid(uid).gid(gid);
    Some((uid, gid))
}

fn ready() -> bool {
    let fd = lifecycle_lock(shm_name().as_encoded_bytes(), true);
    lifecycle_unlock(fd);
    fd >= 0
}

static INTERRUPTED: AtomicBool = AtomicBool::new(false);
extern "C" fn interrupt(_: i32) {
    INTERRUPTED.store(true, Relaxed)
}

pub fn detach_all(slots: &[AtomicI32]) -> i32 {
    // Snapshot the runtime's client table before sending any requests.
    let pids: Vec<_> = slots
        .iter()
        .map(|slot| slot.load(Acquire))
        .filter(|&pid| pid > 0)
        .collect();
    let detach = |pid| detach_pid(pid, &format!("Unable to detach process {pid} via IPC"));
    pids.into_iter().map(detach).max().unwrap_or_else(|| {
        log!("info", "No attached process found.");
        0
    })
}

pub fn follow(pid: i32, agent: &Path, mut child: Child, dir: Option<Directory>) -> Exit {
    let mut running = || matches!(child.try_wait(), Ok(None));
    let sleep = |ms| std::thread::sleep(Duration::from_millis(ms));
    handle(&[INT, TERM], Some(interrupt));
    for _ in 0..60 {
        if !running() || shm_path().exists() && ready() {
            break;
        }
        sleep(50);
    }
    let data = match &dir {
        Some(dir) => format!("force_reinit=1;cuda_late_ptx_dir={}", dir.0.display()),
        None => DEFAULT.into(),
    };
    let attached = if request(pid, &format!("refresh {data}")).is_ok() {
        log!("info", "trace: refreshed existing agent via IPC");
        Ok(())
    } else {
        attach(pid, agent, OsStr::new(&data))
    };
    // The target must release CUDA IPC buffers before stopping the loader.
    while !INTERRUPTED.load(Relaxed) && running() {
        sleep(20);
    }
    let rc = attached.map(|_| detach_pid(pid, "trace: agent IPC detach failed"));
    if INTERRUPTED.load(Relaxed) && running() {
        kill(child.id() as i32, INT);
        let _ = child.wait();
    }
    rc
}

fn cuobjdump() -> PathBuf {
    let usable =
        |s: &OsString| !s.is_empty() && (!s.as_bytes().contains(&b'/') || Path::new(s).exists());
    if let Some(name) = var_os("BPFTIME_CUOBJDUMP").filter(usable) {
        return name.into();
    }
    let roots = "BPFTIME_CUDA_ROOT CUDA_HOME CUDA_PATH LLVMBPF_CUDA_PATH CUDAToolkit_ROOT";
    let local = entries("/usr/local")
        .filter(|e| e.file_name() == "cuda" || e.file_name().as_bytes().starts_with(b"cuda-"))
        .map(|e| e.path());
    roots
        .split_whitespace()
        .filter_map(var_os)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .chain(local)
        .map(|p| p.join("bin/cuobjdump"))
        .find(|p| p.exists())
        .unwrap_or_else(|| "cuobjdump".into())
}

pub struct Directory(PathBuf);
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn prepare(pid: i32, cmd: &mut Command) -> Option<Directory> {
    let ids = owner(pid, cmd);
    let exe = fs::read_link(format!("/proc/{pid}/exe")).ok()?;
    let argv = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
    let candidates = argv
        .split(|&c| c == 0)
        .map(|s| Path::new(OsStr::from_bytes(s)))
        .filter(|p| !p.as_os_str().as_bytes().starts_with(b"-") && *p != exe && p.is_file());
    let mut template = *b"/tmp/bpftime-late-ptx.XXXXXX\0";
    if unsafe { mkdtemp(template.as_mut_ptr().cast()) }.is_null() {
        return None;
    }
    let dir = Directory(OsStr::from_bytes(&template[..template.len() - 1]).into());
    if let Some((uid, gid)) = ids {
        chown(&dir.0, Some(uid), Some(gid)).ok()?;
    }
    let dump = cuobjdump();
    let files = || {
        entries(&dir.0)
            .map(|e| e.path())
            .filter(|p| p.extension() == Some(OsStr::new("ptx")) && p.is_file())
    };
    for path in std::iter::once(exe.as_path()).chain(candidates) {
        for f in files() {
            let _ = fs::remove_file(f);
        }
        let mut cmd = Command::new(&dump);
        cmd.args(["--extract-ptx", "all"]).arg(path);
        cmd.current_dir(&dir.0).env("LD_PRELOAD", "");
        unsafe {
            cmd.pre_exec(|| {
                umask(0o077);
                Ok(())
            });
        }
        if cmd.status().is_ok_and(|s| s.success()) {
            let count = files().count();
            if count > 0 {
                let name = dir.0.display();
                log!("info", "trace: extracted {count} PTX file(s) to {name}");
                return Some(dir);
            }
        }
    }
    None
}
