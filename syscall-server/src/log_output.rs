// SPDX-License-Identifier: MIT
//! Only the consumer owns output descriptors. Producers never wait for it.
use super::*;
use core::sync::atomic::{AtomicBool, Ordering::*};

const PPOLL: i64 = if X86 { 271 } else { 73 };
const SENDTO: i64 = if X86 { 44 } else { 206 };
const MSG_NOSIGNAL: i64 = 0x4000;
const MSG_DONTWAIT: i64 = 0x40;
const CAP: usize = 5 << 20;
const NONBLOCK: i64 = 0o4000;
const PIPE: u32 = 0o010000;
const TTY: u32 = 0o020000;
const REG: u32 = 0o100000;
const SOCKET: u32 = 0o140000;

#[repr(C)]
#[derive(Clone, Copy)]
struct Record {
    level: i32,
    len: u32,
    data: [u8; 1008],
}
const EMPTY: Record = Record {
    level: 0,
    len: 0,
    data: [0; 1008],
};
unsafe extern "C" {
    fn bpftime_shm_log_ring_drain(out: *mut Record, count: usize) -> usize;
    fn bpftime_log_emit(level: i32, data: *const u8, len: usize);
}
#[export_name = "bpftime_log_busy"]
static BUSY: AtomicBool = AtomicBool::new(false);
#[export_name = "bpftime_log_enabled"]
pub(super) static ENABLED: AtomicBool = AtomicBool::new(false);

struct Output {
    path: Path,
    first: Path,
    second: Path,
    file: Option<Fd>,
    remaining: usize,
    kind: u32,
    standalone: bool,
    minimum: i32,
    staged: usize,
    batch: [Record; 64],
}
static mut OUTPUT: Output = Output {
    path: [0; 4096],
    first: [0; 4096],
    second: [0; 4096],
    file: None,
    remaining: 0,
    kind: 0,
    standalone: false,
    minimum: 0,
    staged: 0,
    batch: [EMPTY; 64],
};
fn with_output(f: impl FnOnce(&mut Output)) {
    if !BUSY.swap(true, Acquire) {
        // Only the successful exchange may borrow the batch, including setup.
        let output = &raw mut OUTPUT;
        f(unsafe { &mut *output });
        BUSY.store(false, Release);
    }
}

// The compiled logger probes stdout before accepting the configured sink.
// Only references within the preload library bind here. The host keeps its
// own isatty, including normal errno reporting.
#[export_name = "__wrap_isatty"]
extern "C" fn terminal(fd: i32) -> i32 {
    let mut termios = [0u64; 8];
    let rc = unsafe {
        raw(
            IOCTL,
            fd.into(),
            0x5401,
            termios.as_mut_ptr() as i64,
            0,
            0,
            0,
        )
    };
    i32::from(rc == 0)
}

fn writable(fd: i64) -> bool {
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    let mut p = PollFd {
        fd: fd as i32,
        events: 4,
        revents: 0,
    };
    let mut zero = [0i64; 2];
    let n = unsafe {
        raw(
            PPOLL,
            &raw mut p as i64,
            1,
            zero.as_mut_ptr() as i64,
            0,
            0,
            0,
        )
    };
    n == 1 && p.revents & (4 | 8 | 16 | 32) == 4
}

impl Output {
    fn open_log(&mut self) -> Option<()> {
        // WRONLY | CREAT | APPEND | NONBLOCK | NOFOLLOW
        let fd = sys::open(&self.path, 1 | 0o100 | 0o2000 | NONBLOCK | NOFOLLOW, 0o666).ok()?;
        if unsafe { raw(FLOCK, fd.0, 2 | 4, 0, 0, 0, 0) } != 0 {
            return None;
        }
        let st = Stat::fd(fd.0)?;
        if st.kind() != REG || !st.same(&Stat::path(self.path.as_ptr() as i64, 0x100)?) {
            return None;
        }
        self.remaining = CAP.saturating_sub(st.size());
        self.file = Some(fd);
        Some(())
    }
    fn rotate(&mut self) -> bool {
        let rename = |a: &Path, b: &Path| unsafe {
            raw(
                RENAMEAT,
                AT_FDCWD,
                a.as_ptr() as i64,
                AT_FDCWD,
                b.as_ptr() as i64,
                0,
                0,
            )
        };
        let ok = matches!(rename(&self.first, &self.second), 0 | -2)
            && rename(&self.path, &self.first) == 0;
        self.file = None;
        ok && self.open_log().is_some()
    }
    fn setup(&mut self, target: &[u8]) -> Option<()> {
        if target.is_empty() {
            return None;
        }
        if target == b"console" {
            if self.standalone {
                return Some(());
            }
            self.kind = Stat::fd(2)?.kind();
            return match self.kind {
                SOCKET | REG | PIPE => Some(()),
                TTY => (terminal(2) != 0).then_some(()),
                _ => None,
            };
        }
        let (home, name) = if target.starts_with(b"~") {
            let tail = target.strip_prefix(b"~")?;
            if !tail.starts_with(b"/") {
                return None;
            }
            (unsafe { env(c"HOME")? }, tail)
        } else {
            (&b""[..], target)
        };
        let start = append(&mut self.path, 0, home)?;
        let n = append(&mut self.path, start, name)?;
        self.first = self.path;
        self.second = self.path;
        append(&mut self.first, n, b".1")?;
        append(&mut self.second, n, b".2")?;
        let ptr = self.path.as_ptr() as i64;
        for ch in self.path.iter_mut().take(n).skip(1) {
            if *ch == b'/' {
                *ch = 0;
                unsafe {
                    raw(MKDIRAT, AT_FDCWD, ptr, 0o755, 0, 0, 0);
                }
                *ch = b'/';
            }
        }
        self.open_log()
    }

    // Hold a read reference for exactly one batch. A reader disconnecting
    // after ppoll cannot raise SIGPIPE, and stderr's flags never change.
    fn private_fd(&self) -> Option<Fd> {
        if self.kind == PIPE && !writable(2) {
            return None;
        }
        let fd = unsafe {
            if self.kind == REG {
                raw(FCNTL, 2, 1030, 3, 0, 0, 0)
            } else {
                let access = if self.kind == PIPE { 2 } else { 1 };
                raw(
                    OPENAT,
                    AT_FDCWD,
                    c"/proc/self/fd/2".as_ptr() as i64,
                    access | NONBLOCK | CLOEXEC as i64 | 0o400,
                    0,
                    0,
                    0,
                )
            }
        };
        if fd < 0 {
            return None;
        }
        let fd = Fd(fd);
        (Stat::fd(fd.0)?.kind() == self.kind).then_some(fd)
    }
    fn emit(&mut self, console: i64, level: i32, data: &[u8]) -> bool {
        let prefix: &[u8] = match level {
            ..=-1 => b"",
            0 => b"[trace] ",
            1 => b"[debug] ",
            2 => b"[info] ",
            3 => b"[warning] ",
            4 => b"[error] ",
            5 => b"[critical] ",
            _ => return true,
        };
        let mut line = [0u8; 1040];
        let Some(n) = append(&mut line, 0, prefix).and_then(|n| append(&mut line, n, data)) else {
            return false;
        };
        let n = if level >= 0 {
            let Some(end) = append(&mut line, n, b"\n") else {
                return false;
            };
            end
        } else {
            n
        };
        if self.file.is_some() && n > self.remaining && (!self.rotate() || n > self.remaining) {
            ENABLED.store(false, Release);
            return false;
        }
        let fd = self.file.as_ref().map_or(console, |f| f.0);
        let ptr = line.as_ptr() as i64;
        let written = match self.kind {
            SOCKET => unsafe { raw(SENDTO, fd, ptr, n as i64, MSG_NOSIGNAL | MSG_DONTWAIT, 0, 0) },
            PIPE | TTY if !writable(fd) => return false,
            _ => unsafe { raw(WRITE, fd, ptr, n as i64, 0, 0, 0) },
        };
        if written == n as i64 {
            if self.file.is_some() {
                self.remaining -= n;
            }
            return true;
        }
        if self.file.is_some() || (written < 0 && !matches!(written, -11 | -4)) {
            ENABLED.store(false, Release);
            self.file = None;
        }
        false
    }

    fn flush(&mut self, count: usize) {
        let private = if matches!(self.kind, PIPE | TTY | REG) {
            let Some(fd) = self.private_fd() else { return };
            Some(fd)
        } else {
            None
        };
        let fd = private.as_ref().map_or(2, |f| f.0);
        for i in 0..count {
            let Some(&r) = self.batch.get(i) else { break };
            if r.level < 0 || r.level >= self.minimum {
                if let Some(data) = r.data.get(..r.len as usize) {
                    if !self.emit(fd, r.level, data) {
                        break;
                    }
                }
            }
        }
    }
}
#[no_mangle]
unsafe extern "C" fn bpftime_log_message(level: i32, data: *const u8, len: usize) {
    if bpftime_global_shm_is_initialized() {
        bpftime_log_emit(level, data, len);
        return;
    }
    if !ENABLED.load(Acquire) || data.is_null() {
        return;
    }
    with_output(|out| {
        let n = len.min(1008);
        if out.standalone {
            out.emit(2, level, core::slice::from_raw_parts(data, n));
        } else if let Some(r) = out.batch.get_mut(out.staged) {
            r.level = level;
            r.len = n as u32;
            core::ptr::copy_nonoverlapping(data, r.data.as_mut_ptr(), n);
            out.staged += 1;
        }
    });
}
#[export_name = "bpftime_log_drain"]
pub(super) extern "C" fn drain(final_batch: bool) {
    if !ENABLED.load(Acquire) {
        return;
    }
    with_output(|out| {
        // At most one full ring plus the startup records, even at exit.
        let mut left = 65536 / (8 + size_of::<Record>());
        loop {
            let staged = core::mem::take(&mut out.staged);
            let Some(dst) = out.batch.get_mut(staged..) else {
                break;
            };
            let n = unsafe { bpftime_shm_log_ring_drain(dst.as_mut_ptr(), left.min(dst.len())) };
            if staged + n == 0 {
                break;
            }
            out.flush(staged + n);
            left = left.saturating_sub(n);
            if !final_batch || left == 0 || !ENABLED.load(Acquire) {
                break;
            }
        }
    });
}
extern "C" fn finish() {
    drain(true)
}
#[cfg(any(test, all(feature = "context", target_os = "linux")))]
pub(super) fn level(spec: &[u8], target: &[u8]) -> i32 {
    let logger: &[u8] = if target == b"console" {
        b"stderr"
    } else {
        b"bpftime_logger"
    };
    let mut global = 2;
    let mut named = None;
    for entry in spec.split(|&b| b == b',') {
        let mut parts = entry.splitn(2, |&b| b == b'=');
        let first = parts.next().unwrap_or_default().trim_ascii();
        let (name, value) = match parts.next() {
            Some(value) => (first, value.trim_ascii()),
            None => (&b""[..], first),
        };
        let Some((_, n)) = [
            ("trace", 0),
            ("debug", 1),
            ("info", 2),
            ("warn", 3),
            ("warning", 3),
            ("err", 4),
            ("error", 4),
            ("critical", 5),
            ("off", 6),
        ]
        .into_iter()
        .find(|(s, _)| value.eq_ignore_ascii_case(s.as_bytes())) else {
            continue;
        };
        if name.is_empty() {
            global = n;
        } else if name.eq_ignore_ascii_case(logger) {
            named = Some(n);
        }
    }
    named.unwrap_or(global)
}

#[test]
fn log_levels() {
    for (spec, expected) in [
        (" trace ", 0),
        ("Debug", 1),
        ("info", 2),
        ("warn", 3),
        (" WARNING ", 3),
        ("err", 4),
        ("error", 4),
        ("Critical", 5),
        ("OFF", 6),
        ("stderr=debug", 1),
        ("info, stderr=ERROR", 4),
        (" STDERR = err , debug", 4),
        ("other=off, warn", 3),
        ("stderr=unknown", 2),
    ] {
        assert_eq!(level(spec.as_bytes(), b"console"), expected, "{spec}");
    }
    assert_eq!(level(b"stderr=off,bpftime_logger=trace", b"/tmp/log"), 0);
}

#[no_mangle]
pub(super) unsafe extern "C" fn bpftime_log_setup(target: Name, minimum: i32, standalone: bool) {
    with_output(|out| {
        ENABLED.store(false, Release);
        out.file = None;
        out.staged = 0;
        out.kind = 0;
        out.standalone = standalone;
        out.minimum = minimum;
        if out.setup(CStr::from_ptr(target).to_bytes()).is_some() {
            ENABLED.store(true, Release);
            if standalone {
                atexit(finish);
            }
        }
    });
}
pub(super) fn message(level: i32, bytes: &[u8]) {
    if ENABLED.load(Acquire) {
        unsafe { bpftime_log_message(level, bytes.as_ptr(), bytes.len()) }
    }
}
