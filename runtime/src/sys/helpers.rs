// SPDX-License-Identifier: MIT
use super::task::PROCESS;
use crate::prog::helpers::algorithms::{nanos, EFAULT};
#[cfg(target_os = "linux")]
use core::ffi::CStr;
use core::sync::atomic::Ordering::Relaxed;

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
    bpftime_attach_common::linux::stat(-100, c"/proc/self/task").is_some_and(|st| {
        let links = if X86 { st[2] } else { st[2] >> 32 };
        links == 3
    })
}
#[cfg(target_os = "linux")]
pub fn inode(path: &CStr, dev: Option<&mut u64>) -> u64 {
    let st = some_or_return!(bpftime_attach_common::linux::stat(-100, path), 0);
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
    let rc = unsafe {
        super::raw(
            readv + write as usize,
            [
                pid as usize,
                local.as_ptr() as usize,
                local.len(),
                remote.as_ptr() as usize,
                1,
                0,
            ],
        )
    };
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
                copied: *mut usize,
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
        extern "C" {
            fn getauxval(key: usize) -> usize;
        }
        let base = unsafe { getauxval(33) } as *const u8; // AT_SYSINFO_EHDR
        return_if!(base.is_null());
        use bpftime_attach_common::elf;
        let (phoff, phnum) = elf::program_table(unsafe { &*base.cast() });
        let headers = unsafe { core::slice::from_raw_parts(base.add(phoff).cast(), phnum) };
        // The PT_LOAD covering the ELF header can already be relocated.
        // Translate virtual addresses relative to it, including symbol values.
        let load = headers
            .iter()
            .map(elf::program)
            .find(|ph| ph.kind == 1 && ph.offset == 0);
        let dynamic = headers.iter().map(elf::program).find(|ph| ph.kind == 2);
        let (Some(load), Some(ph)) = (load, dynamic) else {
            return;
        };
        let address = |vaddr: usize| {
            let offset = vaddr.wrapping_sub(load.vaddr);
            (offset < load.filesz).then(|| unsafe { base.add(offset) })
        };
        let dynamic = unsafe {
            core::slice::from_raw_parts(base.add(ph.offset).cast::<[usize; 2]>(), ph.filesz / 16)
        };
        let table = |tag| {
            dynamic
                .iter()
                .find(|d| d[0] == tag)
                .and_then(|d| address(d[1]))
        };
        // DT_HASH.nchain counts the entries in DT_SYMTAB.
        let (Some(hash), Some(strings), Some(symbols)) = (table(4), table(5), table(6)) else {
            return;
        };
        let count = unsafe { hash.cast::<u32>().add(1).read() } as usize;
        for sym in unsafe { core::slice::from_raw_parts(symbols.cast::<[usize; 3]>(), count) } {
            let name = unsafe { CStr::from_ptr(strings.add(sym[0] as u32 as usize).cast()) };
            let Some(addr) = address(sym[1]) else {
                continue;
            };
            match name.to_bytes() {
                b"__vdso_clock_gettime" | b"__kernel_clock_gettime" => {
                    CLOCK.store(addr as usize, Relaxed)
                }
                b"__vdso_getcpu" | b"__kernel_getcpu" => CPU.store(addr as usize, Relaxed),
                _ => {}
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) use vdso::init as init_vdso;

#[cfg(target_os = "linux")]
pub fn cpu(cpu: Option<&mut u32>, node: Option<&mut u32>) -> bool {
    let cpu = cpu.map_or(core::ptr::null_mut(), core::ptr::from_mut);
    let node = node.map_or(core::ptr::null_mut(), core::ptr::from_mut);
    let addr = vdso::CPU.load(core::sync::atomic::Ordering::Relaxed);
    unsafe {
        if addr == 0 {
            return bpftime_attach_common::linux!(309, 168, cpu, node, 0, 0, 0, 0) == 0;
        }
        let f: unsafe extern "C" fn(*mut u32, *mut u32, usize) -> i32 = core::mem::transmute(addr);
        f(cpu, node, 0) == 0
    }
}

pub fn clock(id: i32) -> Option<u64> {
    let mut ts = [0; 2];
    #[cfg(target_os = "linux")]
    let rc = unsafe {
        let addr = vdso::CLOCK.load(core::sync::atomic::Ordering::Relaxed);
        if addr == 0 {
            bpftime_attach_common::linux!(228, 113, id, &raw mut ts, 0, 0, 0, 0) as i32
        } else {
            let f: unsafe extern "C" fn(i32, *mut [u64; 2]) -> i32 = core::mem::transmute(addr);
            f(id, &mut ts)
        }
    };
    #[cfg(target_os = "macos")]
    let rc = unsafe {
        extern "C" {
            fn clock_gettime(id: i32, ts: *mut [u64; 2]) -> i32;
        }
        clock_gettime(id, &mut ts)
    };
    (rc == 0).then(|| nanos(ts))
}

#[cfg(target_os = "linux")]
pub(crate) mod procfs {
    use super::*;
    use crate::{prog::helpers::identity, sys};
    pub(crate) fn proc_reader(path: &CStr) -> Option<impl FnMut(&mut [u8]) -> usize> {
        // Avoid libc cancellation points while holding an async slot.
        use sys::helpers::X86;
        let read = if X86 { 0 } else { 63 };
        struct File(isize);
        impl Drop for File {
            fn drop(&mut self) {
                sys::shm::close(self.0 as i32);
            }
        }
        let fd = sys::shm::open(path, 0o4000, 0); // O_NONBLOCK
        return_if!(fd < 0, None);
        let file = File(fd);
        Some(move |buf: &mut [u8]| loop {
            let File(fd) = &file; // Capture the owner, not just its descriptor.
            let args = [*fd as usize, buf.as_mut_ptr() as usize, buf.len(), 0, 0, 0];
            match unsafe { sys::raw(read, args) } {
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
    #[test]
    fn failed_proc_open_preserves_errno() {
        let before = unsafe { *sys::errno() };
        let missing = proc_bytes::<16>(c"/proc/self/status/missing");
        let after = unsafe { *sys::errno() };
        assert!(missing.is_none());
        assert_eq!(before, after);
    }
    pub(crate) extern "C" fn cgroup_id(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
        identity::cgroup(PROCESS.fork_ready.load(Relaxed))
    }
}
