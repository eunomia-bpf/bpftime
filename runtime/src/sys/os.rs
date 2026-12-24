// SPDX-License-Identifier: MIT
use super::{task::PROCESS, EFAULT};
#[cfg(target_os = "linux")]
use bpftime_attach_common::linux;
#[cfg(target_os = "linux")]
use core::ffi::CStr;
use core::sync::atomic::{AtomicU64, Ordering::Relaxed};

unsafe extern "C" {
    pub(crate) safe fn getpid() -> i32;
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
pub unsafe fn at(nr: usize, path: &CStr, a: usize, b: usize) -> isize {
    let dir = (-100isize) as usize;
    unsafe { super::raw(nr, [dir, path.as_ptr() as usize, a, b, 0, 0]) }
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
pub fn inode(path: &CStr, dev: Option<&mut u64>) -> u64 {
    let st = some_or_return!(linux::stat(-100, path), 0);
    if let Some(d) = dev {
        *d = st[0]
    } else if st[if X86 { 3 } else { 2 }] & 0o170000 != 0o040000 {
        return 0;
    }
    st[1]
}
pub fn tid() -> u32 {
    #[cfg(target_os = "linux")]
    {
        bpftime_attach_common::sys::tid() as u32
    }
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn pthread_threadid_np(t: usize, id: *mut u64) -> i32;
        }
        let mut id = 0;
        unsafe { pthread_threadid_np(0, &mut id) };
        id as u32
    }
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub extern "C" fn node() -> u64 {
    let mut n = 0;
    cpu(None, Some(&mut n));
    n as u64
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
        extern "C" {
            static mach_task_self_: u32;
            fn mach_vm_read_overwrite(
                task: u32,
                src: usize,
                len: usize,
                dst: usize,
                copied: &mut usize,
            ) -> i32;
        }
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
        let Some(load) = programs.clone().find(|p| p.kind == 1 && p.offset == 0) else {
            return;
        };
        let Some(ph) = programs.find(|p| p.kind == 2) else {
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
        let (Some(hash), Some(strings), Some(symbols)) = (table(4), table(5), table(6)) else {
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
pub fn cpu(cpu: Option<&mut u32>, node: Option<&mut u32>) -> bool {
    let addr = vdso::CPU.load(Relaxed);
    unsafe {
        if addr == 0 {
            let cpu = cpu.map_or(core::ptr::null_mut(), core::ptr::from_mut);
            let node = node.map_or(core::ptr::null_mut(), core::ptr::from_mut);
            return linux!(309, 168, cpu, node, 0, 0, 0, 0) == 0;
        }
        let f: unsafe extern "C" fn(Option<&mut u32>, Option<&mut u32>, usize) -> i32 =
            core::mem::transmute(addr);
        f(cpu, node, 0) == 0
    }
}

pub fn clock(id: i32) -> Option<u64> {
    let mut ts = [0; 2];
    #[cfg(target_os = "linux")]
    let rc = unsafe {
        let addr = vdso::CLOCK.load(Relaxed);
        if addr == 0 {
            linux!(228, 113, id, &raw mut ts, 0, 0, 0, 0) as i32
        } else {
            let f: unsafe extern "C" fn(i32, &mut [u64; 2]) -> i32 = core::mem::transmute(addr);
            f(id, &mut ts)
        }
    };
    #[cfg(target_os = "macos")]
    let rc = {
        unsafe extern "C" {
            safe fn clock_gettime(id: i32, ts: &mut [u64; 2]) -> i32;
        }
        clock_gettime(id, &mut ts)
    };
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
        let (mut pos, mut end) = (0, 0);
        Some(core::iter::from_fn(move || {
            if pos == end {
                end = read(&mut buf);
                return_if!(end == 0, None);
                pos = 0;
            }
            pos += 1;
            buf.get(pos - 1).copied()
        }))
    }
    pub fn pid_namespace() -> u64 {
        let mut cached = PROCESS.ino.load(Acquire);
        if cached == 0 {
            let mut device = 0;
            cached = inode(c"/proc/self/ns/pid", Some(&mut device));
            if cached == 0 || cached == u64::MAX {
                cached = u64::MAX; // A failed lookup must not overwrite a concurrent success's device.
            } else {
                PROCESS.dev.store(device, Relaxed);
            }
            PROCESS.ino.store(cached, Release);
        }
        cached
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
