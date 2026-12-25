// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use std::sync::atomic::{AtomicBool, Ordering::Acquire};
use std::{os::unix::fs::chown, time::Duration};

pub(crate) fn shm_path() -> CliResult<PathBuf> {
    // Startup fills this NUL-terminated field before main. Trace never reloads it.
    let name = unsafe { CStr::from_ptr((*agent_config()).global_shm_name.as_ptr()) }.to_bytes();
    let name = OsStr::from_bytes(name.strip_prefix(b"/").unwrap_or(name));
    if Path::new(name).file_name() != Some(name) {
        return Err("trace: invalid shared memory name".into());
    }
    Ok(Path::new("/dev/shm").join(name))
}

unsafe extern "C" {
    safe fn socket(domain: i32, kind: i32, protocol: i32) -> i32;
    fn connect(fd: i32, addr: *const u8, len: u32) -> i32;
    safe fn geteuid() -> u32;
}

pub(super) fn ipc_socket() -> io::Result<UnixStream> {
    // AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC. A successful call transfers ownership.
    let fd = socket(1, 1 | 0x80000, 0);
    return_if!(fd < 0, Err(io::Error::last_os_error()));
    let stream = unsafe { UnixStream::from_raw_fd(fd) };
    let timeout = Some(Duration::from_secs(10));
    stream.set_write_timeout(timeout)?;
    stream.set_read_timeout(timeout)?;
    Ok(stream)
}

fn exchange(pid: i32, message: &str) -> io::Result<Vec<u8>> {
    use std::io::Read;
    let socket = ipc_socket()?;
    // Linux sockaddr_un: native family followed by the abstract name.
    let mut addr = Vec::with_capacity(28);
    addr.extend(1u16.to_ne_bytes());
    write!(addr, "\0bpftime-agent-{pid}")?;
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

pub(crate) fn owner(pid: i32, cmd: &mut Command, path: &Path) -> Option<(u32, u32)> {
    return_if!(geteuid() != 0, None);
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
    let warn = |op: &str, e: io::Error| log!("warning", "trace: {op} {}: {e}", path.display());
    if let Ok(m) = path.metadata() {
        if (m.uid(), m.gid()) != (uid, gid) {
            chown(path, Some(uid), Some(gid)).unwrap_or_else(|e| warn("chown", e));
        }
        if m.mode() & 0o777 != 0o600 {
            let mode = fs::Permissions::from_mode(0o600);
            fs::set_permissions(path, mode).unwrap_or_else(|e| warn("chmod", e));
        }
    }
    // Command clears supplementary groups before dropping uid.
    cmd.uid(uid).gid(gid);
    Some((uid, gid))
}

static INTERRUPTED: AtomicBool = AtomicBool::new(false);
extern "C" fn interrupt(_: i32) {
    INTERRUPTED.store(true, Relaxed)
}

pub(crate) fn detach_all(slots: &[AtomicI32]) -> i32 {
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

pub fn follow(pid: i32, agent: &Path, mut child: Child, shm: &Path, data: &str) -> Exit {
    // Header.magic (offset 0) is stored last with Release when startup finishes.
    let ready = || {
        use std::io::Read;
        let mut magic = [0u8; 8];
        fs::File::open(shm)
            .and_then(|mut f| f.read_exact(&mut magic))
            .is_ok()
            && u64::from_ne_bytes(magic) != 0
    };
    let mut running = || {
        return_if!(matches!(child.try_wait(), Ok(None)), true);
        clear_forwarding();
        false
    };

    let sleep = |ms| std::thread::sleep(Duration::from_millis(ms));
    handle(&[INT, TERM], Some(interrupt));
    for _ in 0..60 {
        if !running() || ready() {
            break;
        }
        sleep(50);
    }
    let attached = if request(pid, &format!("refresh {data}")).is_ok() {
        log!("info", "trace: refreshed existing agent via IPC");
        Ok(())
    } else {
        attach(pid, agent, OsStr::new(data))
    };
    // The target must release CUDA IPC buffers before stopping the loader.
    while !INTERRUPTED.load(Relaxed) && running() {
        sleep(20);
    }
    let rc = attached.map(|_| detach_pid(pid, "trace: agent IPC detach failed"));
    if INTERRUPTED.load(Relaxed) && running() {
        kill(child.id() as i32, INT);
        let _ = child.wait();
        clear_forwarding();
    }
    rc
}
