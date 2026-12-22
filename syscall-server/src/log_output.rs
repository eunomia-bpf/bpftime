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
    fn bpftime_log_level(console: bool) -> i32;
    #[cfg(any(test, feature = "context", feature = "notifier"))]
    fn bpftime_log_emit(level: i32, data: *const u8, len: usize);
}
static BUSY: AtomicBool = AtomicBool::new(false);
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
#[cfg(any(test, feature = "context", feature = "notifier"))]
pub(super) fn message(level: i32, bytes: &[u8]) {
    if !ENABLED.load(Acquire) {
        return;
    }
    if bpftime_global_shm_is_initialized() {
        unsafe { bpftime_log_emit(level, bytes.as_ptr(), bytes.len()) }
        return;
    }
    with_output(|out| {
        let data = &bytes[..bytes.len().min(1008)];
        if out.standalone {
            out.emit(2, level, data);
        } else if let Some(r) = out.batch.get_mut(out.staged) {
            r.level = level;
            r.len = data.len() as u32;
            r.data[..data.len()].copy_from_slice(data);
            out.staged += 1;
        }
    });
}
pub(super) fn drain(final_batch: bool) {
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

pub(super) unsafe fn setup_from_env(standalone: bool) -> i32 {
    let target = getenv(c"BPFTIME_LOG_OUTPUT".as_ptr());
    let target = if target.is_null() || *target == 0 {
        concat!(env!("DEFAULT_LOGGER_OUTPUT_PATH"), "\0")
            .as_ptr()
            .cast()
    } else {
        target
    };
    let level = bpftime_log_level(CStr::from_ptr(target).to_bytes() == b"console");
    bpftime_log_setup(target, level, standalone);
    level
}

#[no_mangle]
unsafe extern "C" fn bpftime_setup_cli_logging() -> i32 {
    let level = setup_from_env(true);
    if ENABLED.load(Acquire) {
        level
    } else {
        6
    }
}

pub(super) unsafe fn bpftime_log_setup(target: Name, minimum: i32, standalone: bool) {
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
#[cfg(all(test, native_tests))]
mod tests {
    use super::*;
    use crate::context::tests::*;
    use std::{
        ffi::CString,
        format, fs,
        io::{Read, Write},
        os::unix::{io::AsRawFd, net::UnixStream},
        vec,
    };
    #[test]
    fn console() {
        isolated(
            &["full", "active", "busy", "pipe", "socket"],
            |case| unsafe {
                unsafe extern "C" {
                    fn alarm(n: u32) -> u32;
                }
                let (mut reader, mut writer) = std::io::pipe().unwrap();
                let (sock, peer) = UnixStream::pair().unwrap();
                drop(peer);
                let dest = if case == "socket" {
                    sock.as_raw_fd()
                } else {
                    writer.as_raw_fd()
                };
                assert_eq!(dup2(dest, 2), 2);
                if case != "busy" {
                    bpftime_initialize_global_shm(0)
                } else {
                    bpftime_destroy_global_shm()
                }
                bpftime_log_setup(c"console".as_ptr(), 2, false);
                assert!(ENABLED.load(Acquire));
                match case {
                    "full" => {
                        alarm(2);
                        let flags = fcntl(2, 3);
                        let n = fcntl(2, 1032);
                        assert!(flags >= 0 && flags & 0o4000 == 0 && n > 0);
                        writer.write_all(&vec![0; n as usize]).unwrap();
                        message(-1, b"full");
                        drain(false);
                        assert!(ENABLED.load(Acquire));
                        assert_eq!(fcntl(2, 3), flags);
                    }
                    "active" => {
                        let mask = || {
                            let mut m = [0; 16];
                            assert_eq!(pthread_sigmask(2, core::ptr::null(), &mut m), 0);
                            m[0]
                        };
                        let before = mask();
                        message(-1, b"active");
                        drain(false);
                        assert_eq!(mask(), before);
                        writer.write_all(b"/").unwrap();
                        message(-1, b"exit");
                        drain(true);
                    }
                    "busy" => {
                        message(2, b"first");
                        BUSY.store(true, Release);
                        message(2, b"busy");
                        BUSY.store(false, Release);
                        message(2, b"last");
                        drain(false);
                    }
                    _ => {
                        drop(reader);
                        signal(13, 0);
                        let mut m = [0; 16];
                        m[0] = 1 << 12;
                        assert_eq!(pthread_sigmask(1, &m, null_mut()), 0);
                        message(-1, b"closed");
                        *__errno_location() = 33;
                        drain(false);
                        assert_eq!(*__errno_location(), 33);
                        return;
                    }
                }
                if case != "full" {
                    drop(writer);
                    assert_eq!(dup2(1, 2), 2);
                    let mut output = std::string::String::new();
                    reader.read_to_string(&mut output).unwrap();
                    assert_eq!(
                        output,
                        if case == "busy" {
                            "[info] first\n[info] last\n"
                        } else {
                            "active/exit"
                        }
                    );
                }
            },
        )
    }

    #[test]
    fn file_batches_and_rotation() {
        isolated(&["direct", "redirect", "rotate"], |case| unsafe {
            bpftime_initialize_global_shm(0);
            let path = format!("/tmp/bpftime-log-{}", getpid());
            let file = fs::File::create_new(&path).unwrap();
            let name = CString::new(path.as_str()).unwrap();
            if case == "rotate" {
                file.set_len(CAP as u64).unwrap()
            }
            let target = if case == "redirect" {
                assert_eq!(dup2(file.as_raw_fd(), 2), 2);
                c"console"
            } else {
                &name
            };
            bpftime_log_setup(target.as_ptr(), 2, false);
            assert!(ENABLED.load(Acquire));
            if case == "rotate" {
                message(-1, b"x");
                assert_eq!(setrlimit(7, &[0, 0]), 0);
                *__errno_location() = 33;
                drain(false);
                assert_eq!(*__errno_location(), 33);
                assert!(!ENABLED.load(Acquire));
                fs::remove_file(format!("{path}.1")).unwrap();
            } else {
                let data = core::array::from_fn::<_, 200, _>(|i| b'A' + (i % 26) as u8);
                for (i, b) in data.iter().enumerate() {
                    message(-1, core::slice::from_ref(b));
                    if (i + 1) % 64 == 0 {
                        drain(false);
                        assert_eq!(file.metadata().unwrap().len(), (i + 1) as u64)
                    }
                }
                drain(true);
                assert_eq!(fs::read(&path).unwrap(), data);
                fs::remove_file(path).unwrap();
            }
        })
    }
}
