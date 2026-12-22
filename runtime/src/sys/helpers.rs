// SPDX-License-Identifier: MIT
use super::{platform, task::Callbacks};
pub(crate) use crate::ffi::callback_active as active;
#[cfg(target_os = "linux")]
use crate::ffi::local_pid;
use crate::ffi::{HelperTls, LeaseFrame};
use crate::prog::helpers::algorithms::{nanos, EFAULT};
#[cfg(target_os = "linux")]
use core::ffi::CStr;
use core::sync::atomic::{AtomicPtr, AtomicUsize};

// Always available, including in a signal or when the task pool is full.
// Only the task and stack pair needs a reservation in .bss.
#[repr(C)]
pub struct PerThread {
    pub helper: HelperTls,
    pub execution: platform::Tls,
    pub callbacks: Callbacks,
    pub task: AtomicUsize,
    pub leases: AtomicPtr<LeaseFrame>,
}
#[cfg(target_os = "linux")]
core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    ".balign 8",
    ".hidden bpftime_tls",
    ".global bpftime_tls",
    ".type bpftime_tls,%tls_object",
    "bpftime_tls:",
    ".zero {size}",
    ".size bpftime_tls, {size}",
    ".popsection",
    size = const size_of::<PerThread>()
);
#[inline(always)]
pub(crate) fn local() -> *mut PerThread {
    #[cfg(target_os = "linux")]
    unsafe {
        let p: *mut PerThread;
        #[cfg(target_arch = "x86_64")]
        core::arch::asm!("mov {0}, [rip + bpftime_tls@GOTTPOFF]", "add {0}, fs:[0]",out(reg)p,options(readonly,nostack));
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("adrp {0}, :gottprel:bpftime_tls","ldr {0}, [{0}, #:gottprel_lo12:bpftime_tls]","mrs {1}, tpidr_el0","add {0}, {0}, {1}",out(reg)p,out(reg)_,options(readonly,nostack));
        #[cfg(target_arch = "riscv64")]
        core::arch::asm!("la.tls.ie {0}, bpftime_tls","add {0}, {0}, tp",out(reg)p,options(readonly,nostack));
        p
    }
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn bpftime_local() -> *mut core::ffi::c_void;
        }
        unsafe { bpftime_local().cast() }
    }
}
#[cfg(target_os = "macos")]
core::arch::global_asm!(
    ".tbss _bpftime_tls_data, {size}, 3",
    ".section __DATA,__thread_vars,thread_local_variables",
    ".p2align 3",
    "_bpftime_tls:",
    ".quad __tlv_bootstrap, 0, _bpftime_tls_data",
    ".text",
    size = const size_of::<PerThread>()
);
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
core::arch::global_asm!(
    ".private_extern _bpftime_local",
    "_bpftime_local:",
    "adrp x0, _bpftime_tls@TLVPPAGE",
    "ldr x0, [x0, _bpftime_tls@TLVPPAGEOFF]",
    "ldr x1, [x0]",
    "br x1"
);
#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
core::arch::global_asm!(
    ".private_extern _bpftime_local",
    "_bpftime_local:",
    "mov rdi, [rip+_bpftime_tls@TLVP]",
    "jmp [rdi]"
);
// Project disjoint fields without borrowing mutable callback or helper state.
pub(super) fn with_task<T>(f: impl FnOnce(&AtomicUsize) -> T) -> T {
    f(unsafe { &(*local()).task })
}
pub(super) fn execution() -> &'static platform::Tls {
    unsafe { &(*local()).execution }
}
// HelperTls is the first field of repr(C) PerThread.
#[forbid(unsafe_code)]
#[inline(always)]
pub fn tls() -> *mut HelperTls {
    local().cast()
}
#[cfg(target_os = "linux")]
pub(crate) const X86: bool = cfg!(target_arch = "x86_64");
#[cfg(target_os = "linux")]
pub unsafe fn at(nr: usize, path: &CStr, a: usize, b: usize) -> isize {
    let dir = (-100isize) as usize;
    super::raw(nr, [dir, path.as_ptr() as usize, a, b, 0, 0])
}
#[cfg(target_os = "linux")]
pub fn inode(path: &CStr, dev: Option<&mut u64>) -> u64 {
    // newfstatat: LP64 st_dev and st_ino occupy the first two words.
    // x86 places nlink before mode, asm-generic places it after.
    let mut st = [0u64; 18];
    let stat = if X86 { 262 } else { 79 };
    let rc = unsafe { at(stat, path, st.as_mut_ptr() as usize, 0) };
    return_if!(rc != 0, 0);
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
        unsafe { super::raw(if X86 { 186 } else { 178 }, [0; 6]) as u32 }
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
    let rc = super::raw(
        readv + write as usize,
        [
            pid as usize,
            local.as_ptr() as usize,
            local.len(),
            remote.as_ptr() as usize,
            1,
            0,
        ],
    );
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
        mach_vm_read_overwrite(mach_task_self_, src, size, dst, &mut copied) == 0 && copied == size
    };
    #[cfg(target_os = "linux")]
    let ok = {
        let pid = if pid == 0 { local_pid() } else { pid };
        let (local, remote) = if write { (src, dst) } else { (dst, src) };
        transfer(pid, &[[local, size]], [remote, size], write) == size
    };
    return_if!(ok, 0);
    -EFAULT
}

// Linux vDSO functions return negative errors directly. Resolve them once
// from the kernel's native ELF64 image, outside callbacks and signal handlers.
#[cfg(target_os = "linux")]
mod vdso {
    use super::*;
    use core::sync::atomic::Ordering::Relaxed;
    pub(super) static CLOCK: AtomicUsize = AtomicUsize::new(0);
    pub(super) static CPU: AtomicUsize = AtomicUsize::new(0);

    pub(crate) unsafe fn init() {
        extern "C" {
            fn getauxval(key: usize) -> usize;
        }
        let base = getauxval(33) as *const u8; // AT_SYSINFO_EHDR
        return_if!(base.is_null());
        let phoff = base.add(32).cast::<usize>().read();
        let phnum = base.add(56).cast::<u16>().read();
        let headers =
            core::slice::from_raw_parts(base.add(phoff).cast::<[usize; 7]>(), phnum as usize);
        // The PT_LOAD covering the ELF header can already be relocated.
        // Translate virtual addresses relative to it, including symbol values.
        let load = headers.iter().find(|ph| ph[0] as u32 == 1 && ph[1] == 0);
        let dynamic = headers.iter().find(|ph| ph[0] as u32 == 2);
        let (Some(load), Some(ph)) = (load, dynamic) else {
            return;
        };
        let address = |vaddr: usize| {
            let offset = vaddr.wrapping_sub(load[2]);
            (offset < load[4]).then(|| base.add(offset))
        };
        let dynamic = core::slice::from_raw_parts(base.add(ph[1]).cast::<[usize; 2]>(), ph[4] / 16);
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
        let count = hash.cast::<u32>().add(1).read() as usize;
        for sym in core::slice::from_raw_parts(symbols.cast::<[usize; 3]>(), count) {
            let name = CStr::from_ptr(strings.add(sym[0] as u32 as usize).cast());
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
            return super::raw(
                if X86 { 309 } else { 168 },
                [cpu as usize, node as usize, 0, 0, 0, 0],
            ) == 0;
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
            super::raw(
                if X86 { 228 } else { 113 },
                [id as usize, &raw mut ts as usize, 0, 0, 0, 0],
            ) as i32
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
