// SPDX-License-Identifier: MIT
use super::{task::PROCESS, EFAULT};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
#[cfg(target_os = "linux")]
use {super::linux, core::ffi::CStr};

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
    static mach_task_self_: u32;
    fn mach_vm_read_overwrite(
        task: u32,
        src: usize,
        len: usize,
        dst: usize,
        copied: &mut usize,
    ) -> i32;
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
#[cfg(target_os = "linux")]
pub(crate) const X86: bool = cfg!(target_arch = "x86_64");
#[cfg(target_os = "linux")]
pub(super) fn thread_dead(tid: u32) -> bool {
    unsafe { crate::linux!(234, 131, local_pid(), tid, 0, 0, 0, 0) == -3 }
}

#[cfg(target_os = "linux")]
pub(crate) fn single_threaded() -> bool {
    // procfs counts "." and ".." plus one directory per live thread.
    linux::stat(-100, c"/proc/self/task").is_some_and(|st| {
        let links = if X86 { st[2] } else { st[2] >> 32 };
        links == 3
    })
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
        let mut copied = 0;
        (unsafe { mach_vm_read_overwrite(mach_task_self_, src, size, dst, &mut copied) } == 0)
            && copied == size
    };
    #[cfg(target_os = "linux")]
    let ok = {
        let pid = if pid == 0 { local_pid() } else { pid };
        let (local, remote) = if write { (src, dst) } else { (dst, src) };
        (unsafe { transfer(pid, &[[local, size]], [remote, size], write) }) == size
    };
    return_if!(ok, 0);
    -EFAULT
}

// Linux vDSO functions [clock_gettime, getcpu] return negative errors directly.
#[cfg(target_os = "linux")]
pub(crate) static VDSO: [core::sync::atomic::AtomicUsize; 2] =
    [const { core::sync::atomic::AtomicUsize::new(0) }; 2];

#[cfg(target_os = "linux")]
pub fn cpu() -> (i32, u32) {
    // getcpu reports both values in one call. The CPU and NUMA helpers
    // use different failure sentinels, including on the raw fallback.
    let (mut cpu, mut node) = (0u32, 0u32);
    type GetCpu = unsafe extern "C" fn(&mut u32, &mut u32, usize) -> i32;
    // Like a nullable C function pointer, zero selects the raw syscall.
    let rc = match unsafe { core::mem::transmute::<usize, Option<GetCpu>>(VDSO[1].load(Relaxed)) } {
        Some(f) => unsafe { f(&mut cpu, &mut node, 0) },
        None => unsafe { crate::linux!(309, 168, &raw mut cpu, &raw mut node, 0, 0, 0, 0) as i32 },
    };
    return_if!(rc != 0, (-1, 0));
    (cpu as i32, node)
}

pub fn clock(id: i32) -> Option<u64> {
    let mut ts = [0; 2];
    #[cfg(target_os = "linux")]
    let rc = {
        type Clock = unsafe extern "C" fn(i32, &mut [u64; 2]) -> i32;
        match unsafe { core::mem::transmute::<usize, Option<Clock>>(VDSO[0].load(Relaxed)) } {
            Some(f) => unsafe { f(id, &mut ts) },
            None => unsafe { crate::linux!(228, 113, id, &raw mut ts, 0, 0, 0, 0) as i32 },
        }
    };
    #[cfg(target_os = "macos")]
    let rc = clock_gettime(id, &mut ts);
    let [sec, ns] = ts;
    (rc == 0).then(|| sec.wrapping_mul(1_000_000_000).wrapping_add(ns))
}

pub const MONOTONIC: i32 = if cfg!(target_os = "linux") { 1 } else { 6 };
pub(crate) fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}
pub fn seed(counter: u64, stack: u64) -> u64 {
    let ns = clock(MONOTONIC).unwrap_or(0);
    static SEQ: AtomicU64 = AtomicU64::new(1);
    const STEP: u64 = 0x9E3779B97F4A7C15;
    match mix(ns ^ mix(counter) ^ mix(stack ^ SEQ.fetch_add(STEP, Relaxed))) {
        0 => STEP,
        s => s,
    }
}

#[cfg(target_os = "linux")]
pub(crate) mod procfs {
    use super::*;
    use core::sync::atomic::Ordering::{Acquire, Release};

    // readlinkat leaves the terminator to the caller. Reject a possibly
    // truncated basename and let a later call retry the lookup.
    pub fn basename(path: &mut [core::ffi::c_char; 4097]) -> Option<usize> {
        let buf = unsafe { core::slice::from_raw_parts_mut(path.as_mut_ptr().cast::<u8>(), 4096) };
        let n = linux::readlink_exe(buf);
        return_if!(n == 0 || n >= 4096, None);
        path[n] = 0;
        let slash = path[..n].iter().rposition(|&b| b == b'/' as _);
        Some(slash.map_or(0, |i| i + 1))
    }

    pub(crate) fn proc_reader(path: &CStr) -> Option<impl FnMut(&mut [u8]) -> usize> {
        // Avoid libc cancellation points while holding an async slot.
        let file = linux::OwnedFd::open(path, 0o4000)?; // O_NONBLOCK
        Some(move |buf: &mut [u8]| file.read(buf))
    }

    pub(crate) fn proc_bytes<const N: usize>(path: &CStr) -> Option<impl Iterator<Item = u8>> {
        let mut read = proc_reader(path)?;
        let mut buf = [0; N];
        let mut pending = 0..0;
        Some(core::iter::from_fn(move || {
            if pending.is_empty() {
                pending = 0..read(&mut buf);
            }
            buf.get(pending.next()?).copied()
        }))
    }

    // Both procfs identities are process-wide until fork. Zero means
    // uninitialized and MAX caches a failed lookup, including under seccomp.
    pub fn cached(slot: &AtomicU64, read: impl FnOnce() -> Option<u64>) -> u64 {
        let old = slot.load(Acquire);
        return_if!(old != 0, old);
        let value = read().unwrap_or(u64::MAX);
        slot.store(value, Release);
        value
    }

    pub fn pid_namespace() -> u64 {
        cached(&PROCESS.ino, || {
            // Publish the device before the inode. A failed lookup must not
            // overwrite a concurrent success's device.
            let [dev, ino, ..] = linux::stat(-100, c"/proc/self/ns/pid")?;
            return_if!(ino == 0 || ino == u64::MAX, None);
            PROCESS.dev.store(dev, Relaxed);
            Some(ino)
        })
    }

    #[test]
    fn failed_proc_open_preserves_errno() {
        let before = crate::sys::host_errno();
        let missing = proc_bytes::<16>(c"/proc/self/status/missing");
        let after = crate::sys::host_errno();
        assert!(missing.is_none());
        assert_eq!(before, after);
    }
}
