// SPDX-License-Identifier: MIT
use super::*;
use core::sync::atomic::{AtomicI32, Ordering::*};

unsafe extern "C" {
    fn setenv(key: Name, value: Name, overwrite: i32) -> i32;
    #[cfg(feature = "cuda")]
    safe fn cuInit(flags: u32) -> i32;
}

#[cfg(any(not(test), native_tests))]
pub(super) fn present(key: &CStr) -> bool {
    with_env(key, |s| s.is_some())
}
static OWNER: AtomicI32 = AtomicI32::new(-1);
struct Lifecycle(i32);
impl Drop for Lifecycle {
    fn drop(&mut self) {
        lifecycle_unlock(self.0)
    }
}
extern "C" fn detach() {
    let pid = getpid();
    if pid == OWNER.load(Acquire) {
        log_output::drain(true);
        unsafe { leave_shm(pid, true) }
    }
}
fn initialize() -> i32 {
    #[cfg(all(any(test, feature = "context"), target_os = "linux"))]
    let _guard = context::Starting::enter();
    let pid = getpid();
    log_output::message(2, b"Starting syscall server..");
    log_output::message(2, b"Initialize syscall server");
    OWNER.store(pid, Release);
    // Startup owns the bootstrap configuration until the session is published.
    let name = unsafe {
        let cfg = &mut *agent_config().cast_mut();
        bootstrap(cfg);
        CStr::from_ptr(cfg.global_shm_name.as_ptr())
    };
    let lock = Lifecycle(lifecycle_lock(name.to_bytes(), false));
    if lock.0 < 0 {
        return -5;
    }
    let reset = match unsafe { open_server_shm(pid) } {
        Ok(reset) => reset,
        Err(rc) => return rc,
    };
    atexit(detach);
    #[cfg(feature = "cuda")]
    if cuInit(0) != 0 {
        return -5;
    }
    if !reset {
        log_output::message(
            1,
            b"start_up: attaching to active syscall-server session; preserving live handlers",
        );
    }
    // The lifecycle lock protects the new epoch and its initial configuration.
    unsafe {
        if reset {
            bpftime_epoch(true);
        }
        #[cfg(all(any(test, feature = "context"), target_os = "linux"))]
        context::configure();
    }
    unsafe { setenv(c"BPFTIME_USED".as_ptr(), c"1".as_ptr(), 0) };
    log_output::message(1, b"Set environment variable BPFTIME_USED");
    log_output::message(2, b"bpftime-syscall-server started");
    0
}

// Positive values denote startup in progress (owner PID) or not yet started.
// A child may take over an incomplete initialization inherited across fork.
pub(super) fn bpftime_start_up() -> i32 {
    static STATE: AtomicI32 = AtomicI32::new(i32::MAX);
    let result = loop {
        let state = STATE.load(Acquire);
        if state <= 0 {
            break state;
        }
        let pid = getpid();
        if state == pid {
            wait_word(STATE.as_ptr().cast(), pid as u32);
        } else if STATE.compare_exchange(state, pid, AcqRel, Acquire).is_ok() {
            let rc = initialize();
            STATE.store(rc, Release);
            wake_word(STATE.as_ptr().cast(), i32::MAX);
            break rc;
        }
    };
    if log_output::ENABLED.load(Acquire) && getpid() == OWNER.load(Acquire) {
        log_output::drain(false)
    }
    result
}

pub(super) fn read(fd: &Fd, buf: &mut [u8]) -> Option<usize> {
    loop {
        let n = fd.read(buf);
        if n != -4 {
            return usize::try_from(n).ok();
        }
    }
}
fn sample(path: &CStr, buf: &mut [u8]) -> Result<usize, i64> {
    read_all(&sys::open_cstr(path, 0, 0)?, buf)
}
pub(super) fn read_all(fd: &Fd, buf: &mut [u8]) -> Result<usize, i64> {
    let mut len = 0;
    while len < buf.len() {
        let n = read(fd, &mut buf[len..]).ok_or(-5i64)?;
        if n == 0 {
            break;
        }
        len += n;
    }
    Ok(len)
}

#[forbid(unsafe_code)]
fn number(bytes: &[u8]) -> Option<u32> {
    let digits = bytes
        .trim_ascii_start()
        .split(|b| !b.is_ascii_digit())
        .next()?;
    core::str::from_utf8(digits).ok()?.parse().ok()
}
#[forbid(unsafe_code)]
pub(super) fn decimal(mut n: u32, buf: &mut [u8; 10]) -> &[u8] {
    let start = 9 - n.checked_ilog10().unwrap_or(0) as usize;
    for b in buf[start..].iter_mut().rev() {
        *b = b'0' + (n % 10) as u8;
        n /= 10;
    }
    &buf[start..]
}
// Keep dispatch and synthetic files on the first successful sysfs value.
pub(super) struct Pmu(&'static CStr, i32, AtomicI32);
impl Pmu {
    const fn new(path: &'static CStr, fallback: i32) -> Self {
        Self(path, fallback, AtomicI32::new(-1))
    }
    fn prefix(&self) -> &'static [u8] {
        if self.0.to_bytes().ends_with(b"/retprobe") {
            b"config:"
        } else {
            b""
        }
    }
    pub(super) fn read(&self) -> i32 {
        let Self(name, fallback, cached) = self;
        let current = cached.load(Relaxed);
        if current >= 0 {
            return current;
        }
        #[cfg(all(test, not(native_tests)))]
        let name = &pmu_tests::fixture(name);
        let mut buf = [0; 32];
        let value = match Stat::path(name, 0) {
            Err(_) => *fallback,
            Ok(_) => match sample(name, &mut buf) {
                Err(e) => return e as i32,
                Ok(_) => buf
                    .strip_prefix(self.prefix())
                    .and_then(number)
                    .map_or(-5, |v| v as i32),
            },
        };
        if value < 0 {
            return value;
        }
        let result = cached.compare_exchange(-1, value, Relaxed, Relaxed);
        result.err().unwrap_or(value)
    }
}
pub(super) static UPROBE: Pmu = Pmu::new(c"/sys/bus/event_source/devices/uprobe/type", 9);
pub(super) static URET: Pmu = Pmu::new(c"/sys/bus/event_source/devices/uprobe/format/retprobe", 0);
pub(super) static KPROBE: Pmu = Pmu::new(c"/sys/bus/event_source/devices/kprobe/type", 8);
pub(super) static KRET: Pmu = Pmu::new(c"/sys/bus/event_source/devices/kprobe/format/retprobe", 0);
const PMUS: [&Pmu; 4] = [&UPROBE, &URET, &KPROBE, &KRET];

const TRACE: &[u8] = b"/sys/kernel/tracing/";
const DEBUG: &[u8] = b"/sys/kernel/debug/tracing/";
fn trace(path: &[u8]) -> Option<&[u8]> {
    path.strip_prefix(TRACE)
        .or_else(|| path.strip_prefix(DEBUG))
}
fn event_list(path: &[u8]) -> bool {
    matches!(trace(path), Some(b"kprobe_events" | b"uprobe_events"))
}
const BASE: u32 = 0x40000000;
const fn syscall_entry(nr: u32) -> u32 {
    BASE + 2 * (nr + 1)
}
#[cfg(any(test, feature = "context"))]
pub(super) const BPF_ENTRY: u32 = syscall_entry(BPF as u32);

#[cfg(any(test, feature = "context"))]
pub(super) fn tracepoint_id(id: u32) -> u32 {
    // Resolve tracefs once at open. Dispatch uses the same syscall id on
    // hosts with and without a readable tracing filesystem.
    if id > 0 && id < BASE {
        for path in [
            c"/sys/kernel/tracing/events/syscalls/sys_enter_bpf/id",
            c"/sys/kernel/debug/tracing/events/syscalls/sys_enter_bpf/id",
        ] {
            let mut buf = [0; 32];
            if sample(path, &mut buf).is_ok() && number(&buf) == Some(id) {
                return BPF_ENTRY;
            }
        }
    }
    id
}
#[forbid(unsafe_code)]
fn syscall_id(event: &[u8]) -> Option<u32> {
    let (name, exit) = match event {
        b"raw_syscalls/sys_enter" => return Some(BASE),
        b"raw_syscalls/sys_exit" => return Some(BASE + 1),
        _ => event
            .strip_prefix(b"syscalls/sys_enter_")
            .map(|s| (s, 0))
            .or_else(|| event.strip_prefix(b"syscalls/sys_exit_").map(|s| (s, 1)))?,
    };
    let table = include_bytes!(concat!(env!("OUT_DIR"), "/syscalls"));
    let mut umount = None;
    for row in table.split(|&b| b == b'\n') {
        let mut fields = row.splitn(2, |&b| b == b' ');
        let key = fields.next()?;
        if key == name || (name == b"umount" && key == b"umount2") {
            let nr = number(fields.next()?)?;
            if nr >= (i32::MAX as u32 - BASE) / 2 - 1 {
                return None;
            }
            let id = syscall_entry(nr) + exit;
            if key == name {
                return Some(id);
            }
            umount = Some(id);
        }
    }
    umount
}
pub(super) fn content(path: &CStr, out: &mut [u8]) -> Option<usize> {
    let p = path.to_bytes();
    if event_list(p) {
        return matches!(sample(path, &mut []), Err(-1 | -2 | -13)).then_some(0);
    }
    if let Some(relative) = trace(p) {
        let event = relative.strip_prefix(b"events/")?.strip_suffix(b"/id")?;
        let mut buf = [0; 32];
        if sample(path, &mut buf).is_ok() && number(&buf).is_some_and(|n| n != 0) {
            return None;
        }
        let id = syscall_id(event).unwrap_or_else(|| {
            let h = TRACE
                .iter()
                .chain(relative)
                .fold(2166136261u32, |h, &b| (h ^ b as u32).wrapping_mul(16777619));
            1024 + h % 100000000
        });
        return join(out, &[decimal(id, &mut [0; 10]), b"\n"]);
    }
    let entry = PMUS.into_iter().find(|entry| entry.0 == path)?;
    let n = u32::try_from(entry.read()).ok()?;
    join(out, &[entry.prefix(), decimal(n, &mut [0; 10])])
}

pub(super) fn writable(flags: i32) -> bool {
    flags & (3 | 0o100 | 0o1000) != 0
}

#[forbid(unsafe_code)]
pub(super) fn redirect_at(
    fd: i32,
    file: Option<&CStr>,
    writable: bool,
    result: &mut Path,
) -> Option<()> {
    let path = file?;
    let name = path.to_bytes();
    if name.starts_with(b"/") || fd == AT_FDCWD as i32 {
        return redirect(path, writable, result);
    }
    let fd = u32::try_from(fd).ok()?;
    let mut link = [0; 64];
    join(&mut link, &[b"/proc/self/fd/", decimal(fd, &mut [0; 10])])?;
    let mut out = [0; 4096];
    let link = cstr(&link)?;
    let n = io(Io::Link(link, &mut out));
    let n = usize::try_from(n).ok()?;
    let dir = CStr::from_bytes_with_nul(out.get(..=n)?).ok()?;
    if n == 0 || Stat::path(dir, 0).ok()?.kind() != 0o040000 {
        return None;
    }
    let sep: &[u8] = if out[n - 1] == b'/' { b"" } else { b"/" };
    join(&mut out[n..], &[sep, name])?;
    redirect(cstr(&out)?, writable, result)
}

const FALLBACK: &[u8] = b"ffffffff81000000 T _stext
ffffffff81000100 T _text
ffffffff81001000 T startup_64
ffffffff81200000 T copy_from_user_nofault
ffffffff81200100 T nmi_uaccess_okay
ffffffff81200200 T finish_task_switch
ffffffff81200300 T __schedule
ffffffff81200400 T sched_switch
ffffffff81200500 T __x64_sys_getpid
ffffffff81200600 T prctl_set_seccomp
ffffffff81200700 T x86_fsbase_write_task
ffffffff81200800 T tls_set
ffffffff82000000 T _etext
";
#[forbid(unsafe_code)]
fn hidden(data: &[u8]) -> bool {
    data.split(|&b| b == b'\n').all(|line| {
        line.iter()
            .position(|&b| b == b' ')
            .is_none_or(|i| line.iter().take(i).all(|&b| b == b'0'))
    })
}
#[forbid(unsafe_code)]
fn rewrite(data: &mut [u8], next: &mut u64) {
    const FS: u64 = 0xffffffff81200700;
    const TLS: u64 = 0xffffffff81200800;
    for line in data.split_mut(|b| *b == b'\n') {
        let Some((field, tail)) = line.split_at_mut_checked(16) else {
            continue;
        };
        let Some(name) = tail
            .strip_prefix(b" ")
            .and_then(|s| s.splitn(2, |&b| b == b' ').nth(1))
        else {
            continue;
        };
        let mut addr = match name.split(|&b| matches!(b, b' ' | b'\t')).next() {
            Some(b"x86_fsbase_write_task") => FS,
            Some(b"tls_set") => TLS,
            _ => {
                let value = *next;
                loop {
                    *next = next.wrapping_add(256);
                    if !matches!(*next, FS | TLS) {
                        break;
                    }
                }
                value
            }
        };
        for b in field.iter_mut().rev() {
            *b = b"0123456789abcdef"[(addr & 15) as usize];
            addr >>= 4;
        }
    }
}
#[forbid(unsafe_code)]
fn write(fd: &Fd, mut bytes: &[u8]) -> Option<()> {
    while !bytes.is_empty() {
        match io(Io::Write(fd.0, bytes)) {
            -4 => continue,
            ..=0 => return None,
            n => bytes = bytes.get(n as usize..)?,
        }
    }
    Some(())
}

// Rewrite complete lines in bounded chunks. A partial read must never
// publish a truncated symbol table.
#[forbid(unsafe_code)]
fn symbols(path: &CStr, dst: &Fd) -> Option<()> {
    let Ok(src) = sys::open_cstr(path, 0, 0) else {
        return write(dst, FALLBACK);
    };
    let mut next = 0xffffffff81010000;
    let mut buf = [0; 8192];
    let mut left = 0;
    let mut any = false;
    while left < buf.len() {
        let Some(n) = read(&src, buf.get_mut(left..)?) else {
            if io(Io::Truncate(dst.0)) != 0 || io(Io::Rewind(dst.0)) != 0 {
                return None;
            }
            return write(dst, FALLBACK);
        };
        let data = buf.get_mut(..left + n)?;
        let end = if n == 0 {
            data.len()
        } else {
            data.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1)
        };
        let lines = data.get_mut(..end)?;
        rewrite(lines, &mut next);
        write(dst, lines)?;
        any |= end > 0;
        if n == 0 {
            return if any { Some(()) } else { write(dst, FALLBACK) };
        }
        left = data.len().checked_sub(end)?;
        data.copy_within(end.., 0);
    }
    None
}

struct Directory {
    path: Path,
    len: usize,
    pid: i32,
}
static mut DIR: Directory = Directory {
    path: [0; 4096],
    len: 0,
    pid: 0,
};
static LOCK: AtomicI32 = AtomicI32::new(0);
fn directory<T>(f: impl FnOnce(&mut Directory, i32) -> T) -> T {
    let pid = getpid();
    // A negative owner PID records contention without losing fork recovery.
    if LOCK.compare_exchange(0, pid, Acquire, Relaxed).is_err() {
        while LOCK.swap(-pid, Acquire).unsigned_abs() == pid as u32 {
            wait_word(LOCK.as_ptr().cast(), (-pid) as u32);
        }
    }
    // Only the owner accesses DIR. A forked child owns its private copy.
    let dir = &raw mut DIR;
    let result = f(unsafe { &mut *dir }, pid);
    if LOCK.swap(0, Release) == -pid {
        wake_word(LOCK.as_ptr().cast(), 1);
    }
    result
}
#[forbid(unsafe_code)]
extern "C" fn cleanup() {
    directory(|dir, pid| {
        if dir.pid != pid {
            return;
        }
        let Some(path) = cstr(&dir.path) else { return };
        if let Ok(fd) = open_cstr(path, DIRECTORY | NOFOLLOW, 0) {
            let mut buf = [0u8; 4096];
            loop {
                let n = io(Io::Entries(fd.0, &mut buf));
                let Some(mut data) = buf.get(..n as usize).filter(|s| !s.is_empty()) else {
                    break;
                };
                // linux_dirent64: reclen at 16, d_name at 19.
                while let Some(&[lo, hi]) = data.get(16..18) {
                    let size = u16::from_ne_bytes([lo, hi]) as usize;
                    let Some((entry, tail)) = data.split_at_checked(size) else {
                        break;
                    };
                    let Some(name) = entry.get(19..).and_then(cstr) else {
                        break;
                    };
                    if name.to_bytes().starts_with(b"_") {
                        io(Io::Unlink(fd.0, name, 0));
                    }
                    data = tail;
                }
            }
        }
        io(Io::Unlink(AT_FDCWD, path, 0x200));
        dir.pid = 0;
    })
}
#[forbid(unsafe_code)]
impl Directory {
    fn create(&mut self, pid: i32) -> Option<()> {
        let mut digits = [0; 10];
        let id = decimal(pid as u32, &mut digits);
        let n = env(c"TMPDIR", |tmp| {
            let root = tmp.unwrap_or(b"/tmp");
            join(&mut self.path, &[root, b"/bpftime-synthetic-fs-", id, b"-"])
        })?;
        let mut rand = 0u32;
        if io(Io::Random(&mut rand)) != 4 {
            return None;
        }
        self.len = append(&mut self.path, n, decimal(rand, &mut [0; 10]))?;
        let path = cstr(&self.path)?;
        if io(Io::Mkdir(path, 0o700)) != 0 {
            return None;
        }
        if self.pid == 0 {
            atexit(cleanup);
        }
        self.pid = pid;
        Some(())
    }
}

pub(super) fn with_kernel() -> bool {
    env(c"BPFTIME_RUN_WITH_KERNEL", |v| {
        matches!(v, Some(b"1" | b"true"))
    })
}

fn kallsyms(path: &[u8]) -> bool {
    path == b"/proc/kallsyms"
}

#[forbid(unsafe_code)]
pub(super) fn redirect(path: &CStr, writable: bool, out: &mut Path) -> Option<()> {
    let p = path.to_bytes();
    if writable && event_list(p) {
        return None;
    }
    let kall = kallsyms(p);
    let mut data = [0; 32];
    let bytes = if kall {
        if let Some(result) = env(c"BPFTIME_KALLSYMS_PATH", |v| v.map(|s| append(out, 0, s))) {
            return result.map(|_| ());
        }
        let mut buf = [0; 1024];
        let n = sample(path, &mut buf).ok()?;
        if n == 0 || !hidden(buf.get(..n)?) {
            return None;
        }
        &[][..]
    } else if p == b"/sys/kernel/btf/vmlinux" {
        if let Some(result) = env(c"BPFTIME_BTF_PATH", |v| v.map(|s| append(out, 0, s))) {
            return result.map(|_| ());
        }
        if with_kernel() {
            return None;
        }
        btf::VMLINUX
    } else {
        let n = content(path, &mut data)?;
        data.get(..n)?
    };
    directory(|dir, pid| {
        if dir.pid != pid {
            dir.create(pid)?
        }
        let end = join(out, &[dir.path.get(..dir.len)?, b"/", p])?;
        for b in out.get_mut(dir.len + 1..end)? {
            if *b == b'/' {
                *b = b'_'
            }
        }
        // Only a completed, read-only file is reusable. The directory itself
        // is the cache index, so there is no second table to invalidate.
        let name = cstr(out)?;
        if Stat::path(name, 0x100).is_ok_and(|st| st.kind() == 0o100000) {
            return Some(());
        }
        let fd = sys::open_cstr(name, 1 | 0o100 | 0o200, 0o600).ok()?;
        let ok = if kall {
            symbols(path, &fd)
        } else {
            write(&fd, bytes)
        };
        if ok.is_none() || io(Io::ReadOnly(fd.0)) != 0 {
            io(Io::Unlink(AT_FDCWD, name, 0));
            return None;
        }
        Some(())
    })
}

#[cfg(all(test, not(native_tests)))]
mod pmu_tests {
    extern crate std;
    use super::*;
    use std::{ffi::CString, fs, io::Write, os::unix::ffi::OsStrExt};

    pub(super) fn fixture(name: &CStr) -> CString {
        let key = name.to_str().unwrap().replace('/', "_");
        let path = std::env::temp_dir().join(std::format!("bpftime-{}{key}", std::process::id()));
        CString::new(path.as_os_str().as_bytes()).unwrap()
    }

    #[test]
    fn synthetic_pmus_match_dispatch() {
        for (pmu, (host, fallback)) in PMUS.into_iter().zip([(7, 9), (3, 0), (6, 8), (3, 0)]) {
            let Pmu(path, _, cached) = pmu;
            let file = fixture(path);
            let file = std::ffi::OsStr::from_bytes(file.to_bytes());
            let prefix = if path.to_bytes().ends_with(b"/type") {
                ""
            } else {
                "config:"
            };
            let check = |value| {
                let mut out = [0xff; 4096];
                content(path, &mut out).unwrap();
                let text = CStr::from_bytes_until_nul(&out).unwrap();
                assert_eq!(text.to_bytes(), std::format!("{prefix}{value}").as_bytes());
                assert_eq!(pmu.read(), value);
            };
            writeln!(fs::File::create_new(file).unwrap(), "{prefix}{host}").unwrap();
            check(host);
            fs::remove_file(file).unwrap();
            check(host);
            cached.store(-1, Relaxed);
            check(fallback);
            cached.store(-1, Relaxed);
        }
    }
}

#[test]
fn synthetic_kallsyms() {
    use std::{collections::HashSet, fmt::Write, string::String};
    let fallback = core::str::from_utf8(FALLBACK).unwrap();
    assert!(fallback.lines().count() >= 3 && fallback.contains(" T _stext"));
    for row in fallback.lines() {
        let mut fields = row.split_whitespace();
        assert_ne!(u64::from_str_radix(fields.next().unwrap(), 16).unwrap(), 0);
        assert!(fields.count() >= 2);
    }
    for name in [
        "_etext",
        "copy_from_user_nofault",
        "nmi_uaccess_okay",
        "finish_task_switch",
    ] {
        assert!(fallback.contains(name))
    }
    assert!(kallsyms(b"/proc/kallsyms"));
    assert!(!kallsyms(b"/proc/self/status") && !kallsyms(b"/proc/kallsyms.bak"));
    assert!(!hidden(FALLBACK));
    assert!(!hidden(
        b"0000000000000000 T _stext\nffffffffc0123456 t nf_conntrack_in\t[livepatch]\n"
    ));
    let mut text = String::new();
    for name in ["__sys_connect", "x86_fsbase_write_task", "tls_set"] {
        writeln!(text, "0000000000000000 T {name}").unwrap();
    }
    for i in 0..8000 {
        writeln!(text, "0000000000000000 T symbol_{i}").unwrap()
    }
    let mut bytes = text.into_bytes();
    assert!(hidden(&bytes));
    rewrite(&mut bytes, &mut 0xffffffff81010000);
    let text = String::from_utf8(bytes).unwrap();
    assert!(text.contains("__sys_connect"));
    assert!(text.contains("ffffffff81200700 T x86_fsbase_write_task"));
    assert!(text.contains("ffffffff81200800 T tls_set"));
    let unique: HashSet<_> = text.lines().map(|s| &s[..16]).collect();
    assert_eq!(unique.len(), 8003);
    assert!(!unique.contains("0000000000000000"));
}
