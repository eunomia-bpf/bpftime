// SPDX-License-Identifier: MIT
use super::{abi::*, task::PROCESS, EFAULT};
use core::ffi::CStr;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
#[cfg(target_os = "linux")]
use {super::linux, core::sync::atomic::AtomicUsize};

unsafe extern "C" {
    pub safe fn sysconf(name: i32) -> isize;
    pub safe fn getpid() -> i32;
    pub safe fn getpagesize() -> i32;
    pub fn getenv(name: crate::Str) -> crate::Str;
    pub(crate) safe fn getuid() -> u32;
    pub(crate) safe fn getgid() -> u32;
    #[cfg(target_os = "linux")]
    pub(crate) safe fn getauxval(key: usize) -> usize;
}
#[cfg(target_os = "macos")]
unsafe extern "C" {
    pub safe fn getprogname() -> crate::Str;
    pub(super) safe fn pthread_cpu_number_np(cpu: &mut usize) -> i32;
    safe fn pthread_threadid_np(t: usize, id: &mut u64) -> i32;
    safe fn clock_gettime(id: i32, ts: &mut [u64; 2]) -> i32;
    #[cfg_attr(target_arch = "x86_64", link_name = "fstat$INODE64")]
    safe fn fstat(fd: i32, st: &mut StatBuf) -> i32;
    #[cfg_attr(target_arch = "x86_64", link_name = "lstat$INODE64")]
    fn lstat(path: crate::Str, st: &mut StatBuf) -> i32;
    static mach_task_self_: u32;
    fn mach_vm_read_overwrite(t: u32, s: usize, n: usize, d: usize, c: &mut usize) -> i32;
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
#[cfg(target_os = "macos")]
pub fn stat(fd: i32, path: &CStr, _: i32) -> Result<[u64; 6], i32> {
    let mut raw = [0; STAT_WORDS];
    let rc = if fd >= 0 {
        fstat(fd, &mut raw)
    } else {
        unsafe { lstat(path.as_ptr(), &mut raw) }
    };
    (rc == 0)
        .then(|| decode_stat(&raw))
        .ok_or_else(|| -super::host_errno())
}

#[cfg(target_os = "linux")]
unsafe fn bpf<T>(cmd: usize, attr: &mut T) -> i64 {
    unsafe { crate::sys!(SYS_BPF, cmd, core::ptr::from_mut(attr), size_of::<T>()) as i64 }
}
#[cfg(target_os = "macos")]
unsafe fn bpf<T>(_: usize, _: &mut T) -> i64 {
    -i64::from(super::EBADF)
}
/// BPF_OBJ_GET_INFO_BY_FD: only the leading type/id words of bpf_prog_info are needed.
pub fn prog_id(fd: i32) -> Result<i32, i64> {
    let mut info = [0i32; 4];
    let mut attr = [u64::from(fd as u32) | (16 << 32), info.as_mut_ptr() as u64];
    let rc = unsafe { bpf(BPF_OBJ_GET_INFO_BY_FD, &mut attr) };
    (rc >= 0).then_some(info[1]).ok_or(rc)
}
/// BPF_PROG_GET_FD_BY_ID: retry transient EAGAIN at the kernel fd table.
pub fn prog_fd(id: u32) -> i64 {
    let mut attr = [id, 0, 0];
    let mut it = (0..5).map(|_| unsafe { bpf(BPF_PROG_GET_FD_BY_ID, &mut attr) });
    it.find(|&r| r != -super::EAGAIN).unwrap_or(-super::EAGAIN)
}

#[cfg(target_os = "linux")]
pub(super) fn thread_dead(tid: u32) -> bool {
    unsafe { crate::sys!(SYS_TGKILL, local_pid(), tid) == -(ESRCH as isize) }
}
#[cfg(target_os = "linux")]
pub(crate) fn single_threaded() -> bool {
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
        let mut n = 0;
        unsafe { mach_vm_read_overwrite(mach_task_self_, src, size, dst, &mut n) == 0 && n == size }
    };
    #[cfg(target_os = "linux")]
    let ok = {
        let p = if pid == 0 { local_pid() } else { pid };
        let (l, r) = if write { (src, dst) } else { (dst, src) };
        unsafe { transfer(p, &[[l, size]], [r, size], write) == size }
    };
    return_if!(ok, 0);
    -EFAULT
}

// Linux vDSO functions [clock_gettime, getcpu] return negative errors directly.
#[cfg(target_os = "linux")]
pub(crate) static VDSO: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
#[cfg(target_os = "linux")]
pub fn cpu() -> (i32, u32) {
    let (mut c, mut n) = (0u32, 0u32);
    type F = unsafe extern "C" fn(&mut u32, &mut u32, usize) -> i32;
    let rc = unsafe {
        match core::mem::transmute::<usize, Option<F>>(VDSO[1].load(Relaxed)) {
            Some(f) => f(&mut c, &mut n, 0),
            None => crate::sys!(SYS_GETCPU, &raw mut c, &raw mut n) as i32,
        }
    };
    return_if!(rc != 0, (-1, 0));
    (c as i32, n)
}
pub fn clock(id: i32) -> Option<u64> {
    let mut ts = [0; 2];
    #[cfg(target_os = "linux")]
    let rc = unsafe {
        type F = unsafe extern "C" fn(i32, &mut [u64; 2]) -> i32;
        match core::mem::transmute::<usize, Option<F>>(VDSO[0].load(Relaxed)) {
            Some(f) => f(id, &mut ts),
            None => crate::sys!(SYS_CLOCK_GETTIME, id, &raw mut ts) as i32,
        }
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
        let n = linux::readlink_exe(&mut path[..4096]);
        return_if!(n == 0 || n >= 4096, None);
        path[n] = 0;
        Some(
            path[..n]
                .iter()
                .rposition(|&b| b == b'/')
                .map_or(0, |i| i + 1),
        )
    }
    pub(crate) fn proc_reader(path: &CStr) -> Option<impl FnMut(&mut [u8]) -> usize> {
        // Avoid libc cancellation points while holding an async slot.
        let file = linux::OwnedFd::open(path, O_NONBLOCK)?;
        Some(move |buf: &mut [u8]| file.read(buf))
    }
    pub(crate) fn proc_bytes<const N: usize>(path: &CStr) -> Option<impl Iterator<Item = u8>> {
        let (mut read, mut buf, mut pending) = (proc_reader(path)?, [0; N], 0..0);
        Some(core::iter::from_fn(move || {
            if pending.is_empty() {
                pending = 0..read(&mut buf);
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
