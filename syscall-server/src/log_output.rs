// SPDX-License-Identifier: MIT
#![cfg_attr(not(test), forbid(unsafe_code))]
//! Only the consumer owns output descriptors. Producers never wait for it.
use super::*;
use core::sync::atomic::{AtomicBool, Ordering::*};

const CAP: usize = 5 << 20;
const PIPE: u32 = S_IFIFO as u32;
const TTY: u32 = S_IFCHR as u32;
const REG: u32 = S_IFREG as u32;
const SOCKET: u32 = S_IFSOCK as u32;

pub(super) static ENABLED: AtomicBool = AtomicBool::new(false);

pub struct Output<const N: usize> {
    paths: [Path; 3],
    file: Option<Fd>,
    remaining: usize,
    kind: u32,
    standalone: bool,
    minimum: i32,
    raw: bool,
    staged: usize,
    batch: [LogRecord; N],
}

fn writable(fd: i64) -> bool {
    let mut p = PollFd(fd as i32, POLLOUT as i16, 0);
    let mask = POLLOUT | POLLERR | POLLHUP | POLLNVAL;
    io(Io::Poll(&mut p, &mut [0; 2])) == 1 && i32::from(p.2) & mask == POLLOUT
}

impl<const N: usize> Output<N> {
    pub const EMPTY: Self = Self {
        paths: [[0; 4096]; 3],
        file: None,
        remaining: 0,
        kind: 0,
        standalone: false,
        minimum: 0,
        raw: true,
        staged: 0,
        batch: [LogRecord::EMPTY; N],
    };

    fn open_log(&mut self, required: usize) -> Option<()> {
        let [base, first, second] = &self.paths;
        let path = cstr(base)?;
        if required > 0 {
            let old = cstr(first)?;
            return_if!(!matches!(io(Io::Rename(old, cstr(second)?)), 0 | -2), None);
            return_if!(io(Io::Rename(path, old)) != 0, None);
            self.file = None;
        }
        let fl = i64::from(O_WRONLY | O_CREAT | O_APPEND | O_NONBLOCK | O_NOFOLLOW);
        let fd = sys::open_cstr(path, fl, 0o666).ok()?;
        return_if!(io(Io::Lock(fd.0)) != 0, None);
        let st = stat(fd.0 as i32, c"", 0).ok().filter(|&s| kind(s) == REG)?;
        let cur = stat(AT_FDCWD as i32, path, AT_SYMLINK_NOFOLLOW).ok()?;
        return_if!(st[..2] != cur[..2], None);
        self.remaining = CAP.saturating_sub(st[5] as usize);
        return_if!(self.remaining < required, None);
        self.file = Some(fd);
        Some(())
    }

    pub fn setup(&mut self, target: &[u8]) -> Option<()> {
        return_if!(target.is_empty() || target.contains(&0), None);
        if target == b"console" {
            return_if!(N == 0, None);
            return_if!(self.standalone, Some(()));
            self.kind = kind(stat(2, c"", 0).ok()?);
            let supported = matches!(self.kind, SOCKET | REG | PIPE);
            return (supported || (self.kind == TTY && terminal(2) != 0)).then_some(());
        }
        self.file = None;
        let [path, first, second] = &mut self.paths;
        let n = match target {
            [b'~', b'/', ..] => env(c"HOME", |h| join(path, &[h?, &target[1..]]))?,
            [b'~', ..] => return None,
            _ => join(path, &[target])?,
        };
        join(first, &[&path[..n], b".1"])?;
        join(second, &[&path[..n], b".2"])?;
        for i in 1..n {
            if path[i] == b'/' {
                path[i] = 0;
                io(Io::Mkdir(cstr(&path[..=i])?, 0o755));
                path[i] = b'/';
            }
        }
        self.open_log(0)
    }

    // The launcher writes full lines directly and observes changes since open.
    pub fn write_file(&mut self, bytes: &[u8]) -> Option<()> {
        let n = bytes.len();
        return_if!(n > CAP, None);
        if N == 0 {
            self.remaining =
                CAP.saturating_sub(stat(self.file.as_ref()?.0 as i32, c"", 0).ok()?[5] as usize);
        }
        return_if!(n > self.remaining && self.open_log(n).is_none(), None);
        (io(Io::Write(self.file.as_ref()?.0, bytes)) == n as i64).then_some(())?;
        self.remaining -= n;
        Some(())
    }

    // Hold a read reference for exactly one batch. A reader disconnecting
    // after ppoll cannot raise SIGPIPE, and stderr's flags never change.
    fn private_fd(&self) -> Option<Fd> {
        return_if!(self.kind == PIPE && !writable(2), None);
        let acc = if self.kind == PIPE { O_RDWR } else { O_WRONLY };
        let fl = i64::from(acc | O_NONBLOCK | O_NOCTTY);
        let fd = match self.kind {
            #[cfg(target_os = "linux")]
            REG => Fd::new(linux::fcntl(2, F_DUPFD_CLOEXEC as usize, 3) as i64).ok()?,
            #[cfg(not(target_os = "linux"))]
            REG => return None,
            _ => sys::open_cstr(c"/proc/self/fd/2", fl, 0).ok()?,
        };
        (kind(stat(fd.0 as i32, c"", 0).ok()?) == self.kind).then_some(fd)
    }
    fn flush(&mut self, count: usize, minimum: i32) {
        return_if!(count == 0);
        let need = matches!(self.kind, PIPE | TTY | REG);
        let private = need.then(|| self.private_fd()).flatten();
        return_if!(need && private.is_none());
        let mut line = [0; 1040];
        for i in 0..count {
            let r = self.batch[i];
            // Both the startup writer and LogRing::drain bound the record length.
            let data = &r.data[..r.len as usize];
            let bytes = match r.level {
                ..0 if self.raw => data,
                level if (minimum..LOG_LEVELS.len() as i32).contains(&level) => {
                    let label = LOG_LEVELS[level as usize].as_bytes();
                    // A bounded record plus the longest label fits in line.
                    let len = join(&mut line, &[b"[", label, b"] ", data, b"\n"]).unwrap_or(0);
                    &line[..len]
                }
                _ => continue,
            };
            if self.file.is_some() {
                return_if!(self.write_file(bytes).is_none(), self.disable());
                continue;
            }
            let fd = private.as_ref().map_or(2, |f| f.0);
            let written = match self.kind {
                SOCKET => io(Io::Send(fd, bytes)),
                PIPE | TTY if !writable(fd) => return,
                _ => io(Io::Write(fd, bytes)),
            };
            if written != bytes.len() as i64 {
                return_if!(written >= 0 || matches!(written, -11 | -4));
                return self.disable();
            }
        }
    }

    fn disable(&mut self) {
        ENABLED.store(false, Release);
        self.file = None;
    }
}
pub fn message(level: i32, bytes: &[u8]) {
    return_if!(!ENABLED.load(Acquire));
    return_if!(is_shm_initialized(), log_emit(level, bytes));
    with_output(|out| {
        return_if!(out.staged >= out.batch.len());
        let record = &mut out.batch[out.staged];
        let data = &bytes[..bytes.len().min(record.data.len())];
        (record.level, record.len) = (level, data.len() as u32);
        record.data[..data.len()].copy_from_slice(data);
        return_if!(out.standalone, out.flush(1, 0));
        out.staged += 1;
    });
}
pub(super) fn drain(final_batch: bool) {
    return_if!(!ENABLED.load(Acquire));
    with_output(|out| {
        // Drain at most one full ring plus the startup records, even at exit.
        let staged = core::mem::take(&mut out.staged);
        let n = drain_logs(&mut out.batch[staged..]);
        out.flush(staged + n, out.minimum);
        if final_batch && staged > 0 && ENABLED.load(Acquire) {
            let n = drain_logs(&mut out.batch[..staged]);
            out.flush(n, out.minimum);
        }
    });
}
extern "C" fn finish() {
    drain(true)
}

pub(super) fn setup_from_env(standalone: bool) -> i32 {
    env(c"BPFTIME_LOG_OUTPUT", |value| {
        let def = option_env!("DEFAULT_LOGGER_OUTPUT_PATH").unwrap_or("");
        let target = value.unwrap_or(def.as_bytes());
        // With no log destination configured, the syscall server still prints
        // warning and error diagnostics so attach failures (e.g. dropped
        // handlers) are visible without BPFTIME_LOG_OUTPUT. Info, debug and
        // raw bpf_trace_printk output stay silent.
        let default_warning = target.is_empty() && !standalone;
        let (target, level) = if default_warning {
            (&b"console"[..], log_level(false).max(3))
        } else {
            (target, log_level(target == b"console"))
        };
        setup(target, level, standalone);
        if default_warning {
            with_output(|out| out.raw = false);
        }
        return_if!(!ENABLED.load(Acquire), 6);
        level
    })
}

pub fn bpftime_setup_cli_logging() -> i32 {
    setup_from_env(true)
}

pub(super) fn setup(target: &[u8], minimum: i32, standalone: bool) {
    with_output(|out| {
        out.disable();
        (out.staged, out.kind, out.standalone, out.minimum) = (0, 0, standalone, minimum);
        out.raw = true;
        let enabled = out.setup(target).is_some();
        ENABLED.store(enabled, Release);
        if enabled && standalone {
            let _ = atexit(finish);
        }
    });
}
#[cfg(all(test, native_tests))]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use crate::context::tests::*;
    use std::{
        format, fs,
        io::Write,
        os::unix::{io::AsRawFd, net::UnixStream},
        vec,
    };
    #[test]
    fn console() {
        let cases = ["full", "active", "busy", "pipe", "socket"];
        isolated(&cases, |case| unsafe {
            let (reader, mut writer) = std::io::pipe().expect("write");
            let (sock, peer) = UnixStream::pair().expect("sock");
            drop(peer);
            let dest = match case {
                "socket" => sock.as_raw_fd(),
                _ => writer.as_raw_fd(),
            };
            assert_eq!(dup2(dest, 2), 2);
            if case != "busy" {
                let _ = initialize_global_shm(0, false);
            } else {
                detach_global_shm();
            }
            setup(b"console", 2, false);
            assert!(ENABLED.load(Acquire));
            let expected = match case {
                "full" => {
                    alarm(2);
                    let flags = fcntl(2, 3);
                    let n = fcntl(2, 1032);
                    assert!(flags >= 0 && flags & 0o4000 == 0 && n > 0);
                    writer.write_all(&vec![0; n as usize]).expect("write");
                    message(-1, b"full");
                    drain(false);
                    assert!(ENABLED.load(Acquire));
                    assert_eq!(fcntl(2, 3), flags);
                    return;
                }
                "active" => {
                    let before = epoll::mask();
                    message(-1, b"active");
                    drain(false);
                    assert_eq!(epoll::mask(), before);
                    writer.write_all(b"/").expect("write");
                    message(-1, b"exit");
                    drain(true);
                    "active/exit"
                }
                "busy" => {
                    message(2, b"first");
                    with_output(|_| message(2, b"busy"));
                    message(2, b"last");
                    drain(false);
                    "[info] first\n[info] last\n"
                }
                _ => {
                    drop(reader);
                    signal(13, 0);
                    epoll::set(1, 1 << 12);
                    message(-1, b"closed");
                    *__errno_location() = 33;
                    drain(false);
                    assert_eq!(*__errno_location(), 33);
                    return;
                }
            };
            drop(writer);
            assert_eq!(dup2(1, 2), 2);
            assert_eq!(std::io::read_to_string(reader).expect("utf8"), expected);
        })
    }

    #[test]
    fn file_batches_and_rotation() {
        isolated(&["direct", "redirect", "rotate"], |case| unsafe {
            let _ = initialize_global_shm(0, false);
            let path = format!("/tmp/bpftime-log-{}", getpid());
            let file = fs::File::create_new(&path).expect("create");
            if case == "rotate" {
                file.set_len(CAP as u64).expect("ok")
            }
            let target = if case == "redirect" {
                assert_eq!(dup2(file.as_raw_fd(), 2), 2);
                b"console".as_slice()
            } else {
                path.as_bytes()
            };
            setup(target, 2, false);
            assert!(ENABLED.load(Acquire));
            if case == "rotate" {
                message(-1, b"x");
                assert_eq!(setrlimit(7, &[0, 0]), 0);
                *__errno_location() = 33;
                drain(false);
                assert_eq!(*__errno_location(), 33);
                assert!(!ENABLED.load(Acquire));
                fs::remove_file(format!("{path}.1")).expect("rm");
            } else {
                let data = core::array::from_fn::<_, 200, _>(|i| b'A' + (i % 26) as u8);
                for (i, b) in data.iter().enumerate() {
                    message(-1, core::slice::from_ref(b));
                    if (i + 1) % 64 == 0 {
                        drain(false);
                        assert_eq!(file.metadata().expect("stat").len(), (i + 1) as u64)
                    }
                }
                drain(true);
                assert_eq!(fs::read(&path).expect("read"), data);
                fs::remove_file(path).expect("rm");
            }
        })
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
mod default_output_tests {
    use super::*;
    use std::process::Command;

    const CHILD: &str = "BPFTIME_DEFAULT_OUTPUT_TEST";

    #[test]
    fn unset_log_output_surfaces_dropped_handlers() {
        if std::env::var_os(CHILD).is_some() {
            unsafe {
                let _ = initialize_global_shm(0, false);
                setup_from_env(false);
                assert!(ENABLED.load(Acquire));

                // Info and raw bpf_trace_printk output stay hidden by default.
                message(2, b"info hidden");
                message(-1, b"raw hidden");

                // One custom event with no attach backend fails to instantiate,
                // the same failure path as a full verihook registry.
                let ctx = create_context();
                assert!(custom_event(-1, 9999, c"missing") >= 0);
                assert_eq!(ctx_run(ctx, 0, -1), 1);
                drain(false);
                assert_eq!(close_context(ctx), 0);
            }
            return;
        }

        let name = std::format!("bpftime-default-output-{}", std::process::id());
        let out = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "log_output::default_output_tests::unset_log_output_surfaces_dropped_handlers",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("BPFTIME_GLOBAL_SHM_NAME", &name)
            .env_remove("BPFTIME_LOG_OUTPUT")
            .output()
            .unwrap();
        let _ = std::fs::remove_file(std::format!("/dev/shm/{name}"));
        assert!(out.status.success(), "child failed: {out:?}");
        let stderr = std::string::String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("[warning] bpftime: 1 handler(s) could not be instantiated: "),
            "stderr: {stderr:?}"
        );
        assert!(!stderr.contains("info hidden"), "stderr: {stderr:?}");
        assert!(!stderr.contains("raw hidden"), "stderr: {stderr:?}");
    }
}
