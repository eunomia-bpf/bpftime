// SPDX-License-Identifier: MIT
use super::{abi::*, task::PROCESS, EFAULT};
use core::ffi::CStr;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
#[cfg(target_os = "linux")]
use {super::linux, core::ptr::from_mut, core::sync::atomic::AtomicUsize};

type Hook = extern "C" fn();
unsafe extern "C" {
    pub safe fn sysconf(name: i32) -> isize;
    pub safe fn getpid() -> i32;
    pub safe fn getpagesize() -> i32;
    pub safe fn atexit(func: Hook) -> i32;
    pub(crate) safe fn pthread_atfork(prepare: Hook, parent: Hook, child: Hook) -> i32;
    pub fn getenv(name: crate::Str) -> crate::Str;
    pub fn setenv(name: crate::Str, value: crate::Str, overwrite: i32) -> i32;
    pub fn unsetenv(name: crate::Str) -> i32;
    pub(crate) safe fn getuid() -> u32;
    pub(crate) safe fn getgid() -> u32;
    #[cfg(target_os = "linux")]
    pub(crate) safe fn getauxval(key: usize) -> usize;
}
#[cfg(target_os = "macos")]
unsafe extern "C" {
    pub safe fn kill(pid: i32, sig: i32) -> i32;
    pub safe fn getprogname() -> crate::Str;
    pub(super) safe fn pthread_cpu_number_np(cpu: &mut usize) -> i32;
    safe fn pthread_threadid_np(thread: usize, id: &mut u64) -> i32;
    safe fn clock_gettime(id: i32, ts: &mut [u64; 2]) -> i32;
    #[cfg_attr(target_arch = "x86_64", link_name = "fstat$INODE64")]
    safe fn fstat(fd: i32, st: &mut StatBuf) -> i32;
    #[cfg_attr(target_arch = "x86_64", link_name = "lstat$INODE64")]
    fn lstat(path: crate::Str, st: &mut StatBuf) -> i32;
    static mach_task_self_: u32;
    fn mach_vm_read_overwrite(vm: u32, src: usize, len: usize, dst: usize, out: &mut usize) -> i32;
}

/// Consume each value before the next getenv. Callers keep the environment stable at startup.
pub fn env<T>(key: &CStr, read: impl FnOnce(Option<&[u8]>) -> T) -> T {
    let ptr = unsafe { getenv(key.as_ptr()) };
    read((!ptr.is_null()).then(|| unsafe { CStr::from_ptr(ptr).to_bytes() }))
}
// Only cache identities when the child handler can invalidate them.
pub(crate) fn cached_id(slot: &AtomicU32, read: impl FnOnce() -> u32) -> u32 {
    return_if!(!PROCESS.fork_ready.load(Relaxed), read());
    let id = slot.load(Relaxed);
    return_if!(id != 0, id);
    let id = read();
    slot.store(id, Relaxed);
    id
}
pub fn local_pid() -> i32 {
    cached_id(&PROCESS.pid, || getpid() as u32) as i32
}
pub fn decode_stat(st: &StatBuf) -> [u64; 6] {
    STAT_FIELDS.map(|(o, n)| (st[o / 8] >> ((o % 8) * 8)) & (u64::MAX >> (64 - n * 8)))
}
#[cfg(target_os = "linux")]
pub use linux::stat_at as stat;
// Both Darwin LP64 stat layouts have dev_t at byte 0 and ino64_t at 8.
#[cfg(target_os = "macos")]
pub fn stat(fd: i32, path: &CStr, _: i32) -> Result<[u64; 6], i32> {
    let mut raw = [0; STAT_WORDS];
    let rc = if fd >= 0 {
        fstat(fd, &mut raw)
    } else {
        unsafe { lstat(path.as_ptr(), &mut raw) }
    };
    return_if!(rc != 0, Err(-super::host_errno()));
    Ok(decode_stat(&raw))
}

#[cfg(target_os = "linux")]
pub fn single_threaded() -> bool {
    // procfs counts "." and ".." plus one directory per live thread.
    linux::stat(AT_FDCWD as i32, c"/proc/self/task").is_some_and(|st| st[2] == 3)
}
#[cfg(target_os = "linux")]
pub fn tid() -> u32 {
    linux::tid() as u32
}
#[cfg(target_os = "macos")]
pub fn tid() -> u32 {
    let mut id = 0;
    pthread_threadid_np(0, &mut id);
    id as u32
}

#[cfg(target_os = "linux")]
pub(crate) use linux::vm_io as transfer;
#[inline(always)]
pub(crate) unsafe fn probe_copy(pid: i32, dst: usize, src: usize, size: usize, write: bool) -> i64 {
    return_if!(dst == 0 || src == 0 || (write && pid != 0), -EFAULT);
    #[cfg(target_os = "macos")]
    let ok = {
        let mut out = 0;
        let rc = unsafe { mach_vm_read_overwrite(mach_task_self_, src, size, dst, &mut out) };
        rc == 0 && out == size
    };
    #[cfg(target_os = "linux")]
    let ok = {
        let (loc, rem) = if write { (src, dst) } else { (dst, src) };
        let target = if pid == 0 { local_pid() } else { pid };
        unsafe { transfer(target, &[[loc, size]], [rem, size], write) == size }
    };
    if ok {
        0
    } else {
        -EFAULT
    }
}

/// Run `f` with a zeroed byte slice: stack-allocated up to 1 KiB, anonymous mmap above (Linux).
pub fn with_scratch<R>(len: usize, f: impl FnOnce(&mut [u8]) -> R) -> Result<R, i32> {
    return_if!(len <= 1024, Ok(f(&mut [0u8; 1024][..len])));
    #[cfg(target_os = "linux")]
    return linux::with_anon(len, f);
    #[cfg(not(target_os = "linux"))]
    Err(-super::E2BIG as i32)
}

/// Fault-safe copy from `src` in the current process into an exclusively owned byte slice.
pub fn probe_read_into(dst: &mut [u8], src: usize) -> i64 {
    return_if!(dst.is_empty(), 0);
    // SAFETY: `dst` is exclusively borrowed and writable; kernel validates `src`.
    unsafe { probe_copy(0, dst.as_mut_ptr() as usize, src, dst.len(), false) }
}
/// Fault-safe NUL-terminated copy from `src` clamped to 4 KiB pages; returns length without NUL.
pub fn probe_read_cstr_into(dst: &mut [u8], src: usize) -> Option<usize> {
    return_if!(src == 0 || dst.is_empty(), None);
    let mut off = 0;
    while off < dst.len() {
        let cur = src.checked_add(off)?;
        let step = (4096 - (cur & 4095)).min(dst.len() - off);
        return_if!(probe_read_into(&mut dst[off..off + step], cur) != 0, None);
        if let Some(nul) = dst[off..off + step].iter().position(|&b| b == 0) {
            return Some(off + nul);
        }
        off += step;
    }
    None
}

// Linux vDSO functions [clock_gettime, getcpu] return negative errors directly.
#[cfg(target_os = "linux")]
pub(crate) static VDSO: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
#[cfg(target_os = "linux")]
pub fn cpu() -> (i32, u32) {
    let (mut cpu_id, mut node) = (0u32, 0u32);
    type GetCpu = unsafe extern "C" fn(&mut u32, &mut u32, usize) -> i32;
    // SAFETY: `VDSO[1]` was populated at startup from the kernel vDSO `__vdso_getcpu`.
    let rc = match VDSO[1].load(Relaxed) {
        0 => unsafe { crate::sys!(SYS_GETCPU, from_mut(&mut cpu_id), from_mut(&mut node)) as i32 },
        entry => unsafe { core::mem::transmute::<usize, GetCpu>(entry)(&mut cpu_id, &mut node, 0) },
    };
    return_if!(rc != 0, (-1, 0));
    (cpu_id as i32, node)
}
pub fn clock(id: i32) -> Option<u64> {
    let mut ts = [0; 2];
    #[cfg(target_os = "linux")]
    type GetTime = unsafe extern "C" fn(i32, &mut [u64; 2]) -> i32;
    #[cfg(target_os = "linux")]
    // SAFETY: `VDSO[0]` was populated at startup from `__vdso_clock_gettime`.
    let rc = match VDSO[0].load(Relaxed) {
        0 => unsafe { crate::sys!(SYS_CLOCK_GETTIME, id, ts.as_mut_ptr()) as i32 },
        entry => unsafe { core::mem::transmute::<usize, GetTime>(entry)(id, &mut ts) },
    };
    #[cfg(target_os = "macos")]
    let rc = clock_gettime(id, &mut ts);
    (rc == 0).then(|| ts[0].wrapping_mul(1_000_000_000).wrapping_add(ts[1]))
}

pub use super::abi::CLOCK_MONOTONIC as MONOTONIC;
pub(crate) fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}
pub fn seed(counter: u64, stack: u64) -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    const STEP: u64 = 0x9E3779B97F4A7C15;
    let ns = clock(MONOTONIC).unwrap_or(0);
    let s = mix(ns ^ mix(counter) ^ mix(stack ^ SEQ.fetch_add(STEP, Relaxed)));
    return_if!(s == 0, STEP);
    s
}

#[cfg(target_os = "linux")]
pub(crate) mod procfs {
    use super::*;
    use core::sync::atomic::Ordering::{Acquire, Release};

    // readlinkat leaves the terminator to the caller; reject truncated paths for retry.
    pub fn basename(path: &mut [u8; 4097]) -> Option<usize> {
        let len = linux::readlink(linux::EXE, &mut path[..4096]).max(0) as usize;
        return_if!(len == 0 || len >= 4096, None);
        path[len] = 0;
        let slash = path[..len].iter().rposition(|&byte| byte == b'/');
        Some(slash.map_or(0, |idx| idx + 1))
    }
    pub(crate) fn proc_bytes<const N: usize>(path: &CStr) -> Option<impl Iterator<Item = u8>> {
        // Avoid libc cancellation points while holding an async slot.
        let file = linux::OwnedFd::open(path, O_NONBLOCK)?;
        let (mut buf, mut pending) = ([0; N], 0..0);
        Some(core::iter::from_fn(move || {
            if pending.is_empty() {
                pending = 0..file.read(&mut buf);
            }
            buf.get(pending.next()?).copied()
        }))
    }
    // Zero means uninitialized and MAX caches a failed lookup, including under seccomp.
    pub fn cached(slot: &AtomicU64, read: impl FnOnce() -> Option<u64>) -> u64 {
        let old = slot.load(Acquire);
        return_if!(old != 0, old);
        let value = read().unwrap_or(u64::MAX);
        slot.store(value, Release);
        value
    }
    pub fn pid_namespace() -> u64 {
        cached(&PROCESS.ino, || {
            // Publish dev before ino so a failed lookup never overwrites a live device.
            let [dev, ino, ..] = linux::stat(AT_FDCWD as i32, c"/proc/self/ns/pid")?;
            return_if!(ino == 0 || ino == u64::MAX, None);
            PROCESS.dev.store(dev, Relaxed);
            Some(ino)
        })
    }

    #[test]
    fn failed_proc_open_preserves_errno() {
        let before = crate::sys::host_errno();
        assert!(proc_bytes::<16>(c"/proc/self/status/missing").is_none());
        assert_eq!(before, crate::sys::host_errno());
    }
}
