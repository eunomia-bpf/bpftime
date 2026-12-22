// SPDX-License-Identifier: MIT
use super::*;
use core::sync::atomic::{AtomicBool, AtomicI32, Ordering::*};
const KILL: i64 = if X86 { 62 } else { 129 };
const FTRUNCATE: i64 = if X86 { 77 } else { 46 };
const LSEEK: i64 = if X86 { 8 } else { 62 };
const GETDENTS64: i64 = if X86 { 217 } else { 61 };
const GETRANDOM: i64 = if X86 { 318 } else { 278 };
const FCHMOD: i64 = if X86 { 91 } else { 52 };

unsafe extern "C" {
    pub(super) fn agent_config() -> *const [c_char; 256];
    fn bpftime_rs_lifecycle_lock(name: Name, reader: bool) -> i32;
    fn bpftime_rs_lifecycle_unlock(fd: i32);
    fn bpftime_initialize_global_shm(mode: i32);
    fn bpftime_created() -> bool;
    fn bpftime_pid_slots(server: bool) -> *const AtomicI32;
    fn bpftime_rs_pid_update(slots: *const AtomicI32, count: usize, pid: i32, add: bool) -> bool;
    fn bpftime_rs_shm_remove(name: Name) -> bool;
    fn bpftime_epoch(advance: bool) -> u64;
    fn setenv(key: Name, value: Name, overwrite: i32) -> i32;
}

static OWNER: AtomicI32 = AtomicI32::new(-1);
static CREATED: AtomicBool = AtomicBool::new(false);
static mut SHM_NAME: [c_char; 256] = [0; 256];
const NAME: Name = (&raw const SHM_NAME).cast();
struct Lifecycle(i32);
impl Drop for Lifecycle {
    fn drop(&mut self) {
        if self.0 >= 0 {
            unsafe { bpftime_rs_lifecycle_unlock(self.0) }
        }
    }
}
fn live(server: bool, skip: i32) -> bool {
    let slots = unsafe { bpftime_pid_slots(server) };
    if slots.is_null() {
        return true;
    }
    // The runtime exposes 1024 atomic pid slots for each role.
    unsafe { core::slice::from_raw_parts(slots, 1024) }
        .iter()
        .any(|slot| {
            let pid = slot.load(Acquire);
            pid > 0
                && pid != skip
                && matches!(unsafe { raw(KILL, pid.into(), 0, 0, 0, 0, 0) }, 0 | -1)
        })
}
extern "C" fn detach() {
    let pid = getpid();
    let local = pid == OWNER.load(Acquire);
    if local {
        log_output::drain(true)
    }
    let owner = local && CREATED.load(Acquire);
    unsafe {
        // Late teardown may have already unmapped both pid tables.
        if bpftime_global_shm_is_initialized() {
            let _lock = owner.then(|| Lifecycle(bpftime_rs_lifecycle_lock(NAME, false)));
            bpftime_rs_pid_update(bpftime_pid_slots(true), 1024, pid, false);
            if owner && !live(true, -1) && !live(false, -1) {
                bpftime_rs_shm_remove(NAME);
            }
        } else if owner {
            bpftime_rs_shm_remove(NAME);
        }
    }
}
type Init = unsafe extern "C" fn(Ptr) -> bool;
unsafe fn initialize(ctx: Ptr, cuda: Option<Init>, configure: unsafe extern "C" fn()) -> i32 {
    #[cfg(all(feature = "context", target_os = "linux"))]
    let _guard = context::Starting::enter();
    let pid = getpid();
    log_output::message(2, b"Starting syscall server..");
    log_output::message(2, b"Initialize syscall server");
    SHM_NAME = *agent_config();
    OWNER.store(pid, Release);
    let _lock = Lifecycle(bpftime_rs_lifecycle_lock(NAME, false));
    bpftime_initialize_global_shm(3); // SHM_CREATE_OR_OPEN
    if !bpftime_global_shm_is_initialized() {
        return -5;
    }
    let created = bpftime_created();
    let reset = created || !live(true, pid);
    let recorded = bpftime_rs_pid_update(bpftime_pid_slots(true), 1024, pid, true);
    if !recorded {
        log_output::message(
            3,
            b"Unable to record alive syscall-server pid; disabling automatic shm removal",
        );
    }
    CREATED.store(created && recorded, Release);
    atexit(detach);
    if cuda.is_some_and(|init| !init(ctx)) {
        return -5;
    }
    if reset {
        bpftime_epoch(true);
    } else {
        log_output::message(
            1,
            b"start_up: attaching to active syscall-server session; preserving live handlers",
        );
    }
    configure();
    setenv(c"BPFTIME_USED".as_ptr(), c"1".as_ptr(), 0);
    log_output::message(1, b"Set environment variable BPFTIME_USED");
    log_output::message(2, b"bpftime-syscall-server started");
    0
}

// Positive values denote startup in progress (owner PID) or not yet started.
// A child may take over an incomplete initialization inherited across fork.
pub(super) unsafe fn bpftime_start_up(
    ctx: Ptr,
    cuda: Option<Init>,
    configure: unsafe extern "C" fn(),
) -> i32 {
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
            let rc = initialize(ctx, cuda, configure);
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

fn read(fd: &Fd, buf: &mut [u8]) -> Option<usize> {
    loop {
        let ptr = buf.as_mut_ptr() as i64;
        let n = unsafe { raw(READ, fd.0, ptr, buf.len() as i64, 0, 0, 0) };
        if n != -4 {
            return usize::try_from(n).ok();
        }
    }
}
fn sample(path: &CStr, buf: &mut [u8]) -> Result<usize, i64> {
    let fd = sys::open_cstr(path, 0, 0)?;
    read_all(&fd, buf)
}
pub(super) fn read_all(fd: &Fd, buf: &mut [u8]) -> Result<usize, i64> {
    let mut len = 0;
    while let Some(rest) = buf.get_mut(len..) {
        if rest.is_empty() {
            break;
        }
        let Some(n) = read(fd, rest) else {
            return Err(-5);
        };
        if n == 0 {
            break;
        }
        len += n;
    }
    Ok(len)
}

fn number(bytes: &[u8]) -> Option<u32> {
    let mut n = 0u32;
    let mut any = false;
    for b in bytes
        .trim_ascii_start()
        .iter()
        .take_while(|b| b.is_ascii_digit())
    {
        n = n.checked_mul(10)?.checked_add((b - b'0') as u32)?;
        any = true;
    }
    any.then_some(n)
}
fn decimal(mut n: u32, buf: &mut [u8; 10]) -> &[u8] {
    let mut start = 10;
    for b in buf.iter_mut().rev() {
        *b = b'0' + (n % 10) as u8;
        start -= 1;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    buf.get(start..).unwrap_or_default()
}
type Pmu = (&'static CStr, i32, bool, AtomicI32);
static PMUS: [Pmu; 4] = [
    (
        c"/sys/bus/event_source/devices/uprobe/type",
        9,
        false,
        AtomicI32::new(-1),
    ),
    (
        c"/sys/bus/event_source/devices/uprobe/format/retprobe",
        0,
        true,
        AtomicI32::new(-1),
    ),
    (
        c"/sys/bus/event_source/devices/kprobe/type",
        8,
        false,
        AtomicI32::new(-1),
    ),
    (
        c"/sys/bus/event_source/devices/kprobe/format/retprobe",
        0,
        true,
        AtomicI32::new(-1),
    ),
];
// Redirected files are reused. Keep dispatch on the same first successful
// value, even if sysfs becomes inaccessible after the loader reads it.
fn pmu(&(name, fallback, format, ref cached): &Pmu) -> i32 {
    let current = cached.load(Relaxed);
    if current >= 0 {
        return current;
    }
    #[cfg(all(test, not(native_tests)))]
    let name = &pmu_tests::fixture(name);
    let value = read_pmu(name, fallback, format);
    if value < 0 {
        return value;
    }
    match cached.compare_exchange(-1, value, Relaxed, Relaxed) {
        Ok(_) => value,
        Err(winner) => winner,
    }
}
fn read_pmu(name: &CStr, fallback: i32, format: bool) -> i32 {
    let mut buf = [0; 32];
    if Stat::path(name.as_ptr() as i64, 0).is_none() {
        return fallback;
    }
    if let Err(err) = sample(name, &mut buf) {
        return err as i32;
    }
    let prefix: &[u8] = if format { b"config:" } else { b"" };
    buf.strip_prefix(prefix)
        .and_then(number)
        .map_or(-5, |n| n as i32)
}
pub(super) fn determine_uprobe_perf_type() -> i32 {
    pmu(&PMUS[0])
}
pub(super) fn determine_uprobe_retprobe_bit() -> i32 {
    pmu(&PMUS[1])
}
pub(super) fn determine_kprobe_perf_type() -> i32 {
    pmu(&PMUS[2])
}
pub(super) fn determine_kprobe_retprobe_bit() -> i32 {
    pmu(&PMUS[3])
}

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
#[cfg(feature = "context")]
pub(super) const BPF_ENTRY: u32 = syscall_entry(BPF as u32);

#[cfg(feature = "context")]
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
fn syscall_id(event: &[u8]) -> Option<u32> {
    let (name, exit) = match event {
        b"raw_syscalls/sys_enter" => return Some(BASE),
        b"raw_syscalls/sys_exit" => return Some(BASE + 1),
        _ => {
            if let Some(name) = event.strip_prefix(b"syscalls/sys_enter_") {
                (name, 0)
            } else {
                (event.strip_prefix(b"syscalls/sys_exit_")?, 1)
            }
        }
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
        let end = append(out, 0, decimal(id, &mut [0; 10]))?;
        return append(out, end, b"\n");
    }
    let entry @ (_, _, format, _) = PMUS.iter().find(|entry| entry.0 == path)?;
    let n = u32::try_from(pmu(entry)).ok()?;
    let start = if *format {
        append(out, 0, b"config:")?
    } else {
        0
    };
    append(out, start, decimal(n, &mut [0; 10]))
}

pub(super) unsafe fn bpftime_redirect_at(
    fd: i32,
    file: Name,
    writable: bool,
    result: &mut Path,
) -> bool {
    if file.is_null() {
        return false;
    }
    let path = CStr::from_ptr(file);
    let name = path.to_bytes();
    if name.starts_with(b"/") || fd == AT_FDCWD as i32 {
        return redirect(path, writable, result).is_some();
    }
    if fd < 0 {
        return false;
    }
    let out = &mut [0u8; 4096];
    let mut link = [0; 64];
    let Some(_) = append(&mut link, 0, b"/proc/self/fd/")
        .and_then(|n| append(&mut link, n, decimal(fd as u32, &mut [0; 10])))
    else {
        return false;
    };
    let n = raw(
        READLINKAT,
        AT_FDCWD,
        link.as_ptr() as i64,
        out.as_mut_ptr() as i64,
        4096,
        0,
        0,
    );
    if !(1..4096).contains(&n) {
        return false;
    }
    let n = n as usize;
    out[n] = 0;
    if !Stat::path(out.as_ptr() as i64, 0).is_some_and(|s| s.kind() == 0o040000) {
        return false;
    }
    let pos = if out.get(n - 1) == Some(&b'/') {
        Some(n)
    } else {
        append(out, n, b"/")
    };
    pos.and_then(|i| append(out, i, name))
        .and_then(|_| redirect(CStr::from_ptr(out.as_ptr().cast()), writable, result))
        .is_some()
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
fn hidden(data: &[u8]) -> bool {
    data.split(|&b| b == b'\n').all(|line| {
        line.iter()
            .position(|&b| b == b' ')
            .is_none_or(|i| line.iter().take(i).all(|&b| b == b'0'))
    })
}
fn rewrite(data: &mut [u8], next: &mut u64) {
    const FS: u64 = 0xffffffff81200700;
    const TLS: u64 = 0xffffffff81200800;
    for line in data.split_mut(|b| *b == b'\n') {
        let Some((field, tail)) = line.split_at_mut_checked(16) else {
            continue;
        };
        let Some(rest) = tail.strip_prefix(b" ") else {
            continue;
        };
        let Some(name) = rest.splitn(2, |&b| b == b' ').nth(1) else {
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
fn write(fd: &Fd, mut bytes: &[u8]) -> Option<()> {
    while !bytes.is_empty() {
        let ptr = bytes.as_ptr() as i64;
        let n = unsafe { raw(WRITE, fd.0, ptr, bytes.len() as i64, 0, 0, 0) };
        match n {
            -4 => continue,
            ..=0 => return None,
            _ => bytes = bytes.get(n as usize..)?,
        }
    }
    Some(())
}

// Rewrite complete lines in bounded chunks. A partial read must never
// publish a truncated symbol table.
fn symbols(path: &CStr, dst: &Fd) -> Option<()> {
    let Ok(src) = sys::open_cstr(path, 0, 0) else {
        return write(dst, FALLBACK);
    };
    let mut next = 0xffffffff81010000;
    let mut buf = [0; 8192];
    let mut left = 0;
    let mut any = false;
    loop {
        let Some(n) = read(&src, buf.get_mut(left..)?) else {
            if unsafe { raw(FTRUNCATE, dst.0, 0, 0, 0, 0, 0) } != 0
                || unsafe { raw(LSEEK, dst.0, 0, 0, 0, 0, 0) } != 0
            {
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
        left = maps::keep_tail(data, end)?;
        if left == 8192 {
            return None;
        }
    }
}

const UNLINKAT: i64 = if X86 { 263 } else { 35 };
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
extern "C" fn cleanup() {
    directory(|dir, pid| {
        if dir.pid != pid {
            return;
        }
        if let Ok(fd) = sys::open(&dir.path, DIRECTORY | NOFOLLOW, 0) {
            let mut buf = [0u8; 4096];
            loop {
                let n = unsafe { raw(GETDENTS64, fd.0, buf.as_mut_ptr() as i64, 4096, 0, 0, 0) };
                if n <= 0 {
                    break;
                }
                let Some(mut data) = buf.get(..n as usize) else {
                    break;
                };
                // linux_dirent64: reclen at 16, d_name at 19.
                while !data.is_empty() {
                    let Some(&[lo, hi]) = data.get(16..18) else {
                        break;
                    };
                    let size = u16::from_ne_bytes([lo, hi]) as usize;
                    let Some((entry, tail)) = data.split_at_checked(size) else {
                        break;
                    };
                    let Some(name) = entry.get(19..) else { break };
                    if name.starts_with(b"_") {
                        unsafe {
                            raw(UNLINKAT, fd.0, name.as_ptr() as i64, 0, 0, 0, 0);
                        }
                    }
                    data = tail;
                }
            }
        }
        unsafe {
            raw(UNLINKAT, AT_FDCWD, dir.path.as_ptr() as i64, 0x200, 0, 0, 0);
        }
        dir.pid = 0;
    })
}
impl Directory {
    fn create(&mut self, pid: i32) -> Option<()> {
        let tmp = unsafe { env(c"TMPDIR") }.unwrap_or(b"/tmp");
        let n = append(&mut self.path, 0, tmp)?;
        let n = append(&mut self.path, n, b"/bpftime-synthetic-fs-")?;
        let n = append(&mut self.path, n, decimal(pid as u32, &mut [0; 10]))?;
        let n = append(&mut self.path, n, b"-")?;
        let mut rand = 0u32;
        if unsafe { raw(GETRANDOM, &raw mut rand as i64, 4, 0, 0, 0, 0) } != 4 {
            return None;
        }
        self.len = append(&mut self.path, n, decimal(rand, &mut [0; 10]))?;
        if unsafe { raw(MKDIRAT, AT_FDCWD, self.path.as_ptr() as i64, 0o700, 0, 0, 0) } != 0 {
            return None;
        }
        if self.pid == 0 {
            unsafe {
                atexit(cleanup);
            }
        }
        self.pid = pid;
        Some(())
    }
}

fn kallsyms(path: &[u8]) -> bool {
    path == b"/proc/kallsyms"
}

pub(super) fn redirect(path: &CStr, writable: bool, out: &mut Path) -> Option<()> {
    let p = path.to_bytes();
    if writable && event_list(p) {
        return None;
    }
    let kall = kallsyms(p);
    let mut data = [0; 32];
    let bytes = if kall {
        if let Some(value) = unsafe { env(c"BPFTIME_KALLSYMS_PATH") } {
            append(out, 0, value)?;
            return Some(());
        }
        let mut buf = [0; 1024];
        let n = sample(path, &mut buf).ok()?;
        if n == 0 || !hidden(buf.get(..n)?) {
            return None;
        }
        &[][..]
    } else if p == b"/sys/kernel/btf/vmlinux" {
        append(out, 0, unsafe { env(c"BPFTIME_BTF_PATH")? })?;
        return Some(());
    } else {
        let n = content(path, &mut data)?;
        data.get(..n)?
    };
    directory(|dir, pid| {
        if dir.pid != pid {
            dir.create(pid)?
        }
        let n = append(out, 0, dir.path.get(..dir.len)?)?;
        let n = append(out, n, b"/")?;
        let end = append(out, n, p)?;
        for b in out.get_mut(n..end)? {
            if *b == b'/' {
                *b = b'_'
            }
        }
        // Only a completed, read-only file is reusable. The directory itself
        // is the cache index, so there is no second table to invalidate.
        if Stat::path(out.as_ptr() as i64, 0x100).is_some_and(|st| st.kind() == 0o100000) {
            return Some(());
        }
        let fd = sys::open(out, 1 | 0o100 | 0o200, 0o600).ok()?;
        let ok = if kall {
            symbols(path, &fd)
        } else {
            write(&fd, bytes)
        };
        if ok.is_none() || unsafe { raw(FCHMOD, fd.0, 0o400, 0, 0, 0, 0) } != 0 {
            unsafe {
                raw(UNLINKAT, AT_FDCWD, out.as_ptr() as i64, 0, 0, 0, 0);
            }
            return None;
        }
        Some(())
    })
}
pub(super) unsafe fn bpftime_redirect(path: Name, writable: bool, out: &mut Path) -> bool {
    !path.is_null() && redirect(CStr::from_ptr(path), writable, out).is_some()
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
        let cases = [
            (determine_uprobe_perf_type as fn() -> i32, 7, 9),
            (determine_uprobe_retprobe_bit, 3, 0),
            (determine_kprobe_perf_type, 6, 8),
            (determine_kprobe_retprobe_bit, 3, 0),
        ];
        for ((path, _, format, cached), (read, host, fallback)) in PMUS.iter().zip(cases) {
            let file = fixture(path);
            let file = std::ffi::OsStr::from_bytes(file.to_bytes());
            let prefix = if *format { "config:" } else { "" };
            let check = |value| {
                let mut out = [0xff; 4096];
                content(path, &mut out).unwrap();
                let text = CStr::from_bytes_until_nul(&out).unwrap();
                assert_eq!(text.to_bytes(), std::format!("{prefix}{value}").as_bytes());
                assert_eq!(read(), value);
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
