// SPDX-License-Identifier: MIT
use super::{task::PROCESS, EFAULT};
use core::sync::atomic::{AtomicU64, Ordering::Relaxed};
#[cfg(target_os = "linux")]
use {bpftime_attach_common::linux, core::ffi::CStr};

unsafe extern "C" {
    pub(super) safe fn sysconf(name: i32) -> isize;
    pub(crate) safe fn getpid() -> i32;
    pub(crate) safe fn getuid() -> u32;
    pub(crate) safe fn getgid() -> u32;
}
#[cfg(target_os = "macos")]
unsafe extern "C" {
    pub(crate) safe fn getprogname() -> crate::Name;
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

pub fn local_pid() -> i32 {
    let p = PROCESS.pid.load(Relaxed);
    return_if!(p != 0, p);
    let p = getpid();
    if PROCESS.fork_ready.load(Relaxed) {
        PROCESS.pid.store(p, Relaxed);
    }
    p
}
#[cfg(target_os = "linux")]
pub(crate) const X86: bool = cfg!(target_arch = "x86_64");
#[cfg(target_os = "linux")]
pub(super) fn thread_dead(tid: u32) -> bool {
    unsafe { linux!(234, 131, local_pid(), tid, 0, 0, 0, 0) == -3 }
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
pub fn directory_inode(path: &CStr) -> Option<u64> {
    let st = linux::stat(-100, path)?;
    let mode = st[if X86 { 3 } else { 2 }];
    (mode & 0o170000 == 0o040000).then_some(st[1])
}

#[cfg(target_os = "linux")]
pub fn tid() -> u32 {
    bpftime_attach_common::sys::tid() as u32
}
#[cfg(target_os = "macos")]
pub fn tid() -> u32 {
    let mut id = 0;
    pthread_threadid_np(0, &mut id);
    id as u32
}

#[cfg(target_os = "linux")]
pub unsafe fn transfer(pid: i32, local: &[[usize; 2]], remote: [usize; 2], write: bool) -> usize {
    // LP64 iovec pairs. Raw process_vm_readv/writev keep faults out of host errno.
    let readv = if X86 { 310 } else { 270 };
    let local_ptr = local.as_ptr() as usize;
    let remote_ptr = remote.as_ptr() as usize;
    let args = [pid as usize, local_ptr, local.len(), remote_ptr, 1, 0];
    let rc = unsafe { super::raw(readv + write as usize, args) };
    rc.max(0) as usize
}
#[inline(always)]
pub unsafe fn probe_copy(pid: i32, dst: usize, src: usize, size: usize, write: bool) -> i64 {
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

// Linux vDSO functions return negative errors directly. Resolve them once
// from the kernel's native ELF64 image, outside callbacks and signal handlers.
#[cfg(target_os = "linux")]
mod vdso {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    pub(super) static CLOCK: AtomicUsize = AtomicUsize::new(0);
    pub(super) static CPU: AtomicUsize = AtomicUsize::new(0);

    pub(crate) unsafe fn init() {
        use bpftime_attach_common::elf;
        unsafe extern "C" {
            safe fn getauxval(key: usize) -> usize;
        }
        let base = getauxval(33) as *const u8; // AT_SYSINFO_EHDR
        return_if!(base.is_null());
        // The kernel supplies the native ELF header and its program table.
        let headers = unsafe {
            let (off, n) = elf::program_table(&*base.cast());
            core::slice::from_raw_parts(base.add(off).cast(), n)
        };
        // The PT_LOAD covering the ELF header can already be relocated.
        // Translate virtual addresses relative to it, including symbol values.
        let mut programs = headers.iter().map(elf::program);
        let load = programs.clone().find(|p| p.kind == 1 && p.offset == 0);
        let (Some(load), Some(ph)) = (load, programs.find(|p| p.kind == 2)) else {
            return;
        };
        let address = |vaddr: usize| {
            let offset = vaddr.wrapping_sub(load.vaddr);
            (offset < load.filesz).then_some(base.wrapping_add(offset))
        };
        let dynamic = unsafe {
            core::slice::from_raw_parts(base.add(ph.offset).cast::<[usize; 2]>(), ph.filesz / 16)
        };
        let table = |tag| address(dynamic.iter().find(|d| d[0] == tag)?[1]);
        // DT_HASH.nchain counts the entries in DT_SYMTAB.
        let [Some(hash), Some(strings), Some(symbols)] = [4, 5, 6].map(table) else {
            return;
        };
        let symbols = unsafe {
            let count = hash.cast::<u32>().add(1).read() as usize;
            core::slice::from_raw_parts(symbols.cast::<[usize; 3]>(), count)
        };
        for sym in symbols {
            let name = unsafe { CStr::from_ptr(strings.add(sym[0] as u32 as usize).cast()) };
            let slot = match name.to_bytes() {
                b"__vdso_clock_gettime" | b"__kernel_clock_gettime" => &CLOCK,
                b"__vdso_getcpu" | b"__kernel_getcpu" => &CPU,
                _ => continue,
            };
            if let Some(addr) = address(sym[1]) {
                slot.store(addr as usize, Relaxed);
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) use vdso::init as init_vdso;

#[cfg(target_os = "linux")]
pub fn cpu() -> (i32, u32) {
    // getcpu reports both values in one call. The CPU and NUMA helpers
    // use different failure sentinels, including on the raw fallback.
    let (mut cpu, mut node) = (0u32, 0u32);
    type GetCpu = unsafe extern "C" fn(&mut u32, &mut u32, usize) -> i32;
    // Like a nullable C function pointer, zero selects the raw syscall.
    let f: Option<GetCpu> = unsafe { core::mem::transmute(vdso::CPU.load(Relaxed)) };
    let rc = match f {
        Some(f) => unsafe { f(&mut cpu, &mut node, 0) },
        None => unsafe { linux!(309, 168, &raw mut cpu, &raw mut node, 0, 0, 0, 0) as i32 },
    };
    return_if!(rc != 0, (-1, 0));
    (cpu as i32, node)
}

pub fn clock(id: i32) -> Option<u64> {
    let mut ts = [0; 2];
    #[cfg(target_os = "linux")]
    let rc = {
        type Clock = unsafe extern "C" fn(i32, &mut [u64; 2]) -> i32;
        let f: Option<Clock> = unsafe { core::mem::transmute(vdso::CLOCK.load(Relaxed)) };
        match f {
            Some(f) => unsafe { f(id, &mut ts) },
            None => unsafe { linux!(228, 113, id, &raw mut ts, 0, 0, 0, 0) as i32 },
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
        let exe = c"/proc/self/exe".as_ptr();
        let p = path.as_mut_ptr();
        let n = unsafe { linux!(267, 78, -100isize, exe, p, 4096, 0, 0) } as usize;
        return_if!(n >= 4096, None);
        path[n] = 0;
        let slash = path[..n].iter().rposition(|&b| b == b'/' as _);
        Some(slash.map_or(0, |i| i + 1))
    }

    pub(crate) fn proc_reader(path: &CStr) -> Option<impl FnMut(&mut [u8]) -> usize> {
        // Avoid libc cancellation points while holding an async slot.
        let file = linux::OwnedFd::open(path, 0o4000)?; // O_NONBLOCK
        Some(move |buf: &mut [u8]| loop {
            let fd = file.as_raw();
            match unsafe { linux!(0, 63, fd, buf.as_mut_ptr(), buf.len(), 0, 0, 0) } {
                n if n > 0 => return n as usize,
                -4 => continue, // EINTR
                _ => return 0,
            }
        })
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
        let before = unsafe { *crate::sys::errno() };
        let missing = proc_bytes::<16>(c"/proc/self/status/missing");
        let after = unsafe { *crate::sys::errno() };
        assert!(missing.is_none());
        assert_eq!(before, after);
    }
}
