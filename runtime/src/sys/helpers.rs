// SPDX-License-Identifier: MIT
use super::{platform, task::Callbacks};
use crate::ffi::HelperTls;
#[cfg(target_os = "linux")]
use core::ffi::CStr;
use core::sync::atomic::AtomicUsize;

// Always available, including in a signal or when the task pool is full.
// Only the task and stack pair needs a reservation in .bss.
#[repr(C)]
pub struct PerThread {
    pub helper: HelperTls,
    pub execution: platform::Tls,
    pub callbacks: Callbacks,
    pub task: AtomicUsize,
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
pub(crate) unsafe fn local() -> *mut PerThread {
    #[cfg(target_os = "linux")]
    {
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
        bpftime_local().cast()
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
#[inline(always)]
pub unsafe fn tls() -> *mut HelperTls {
    &raw mut (*local()).helper
}
pub unsafe fn active() -> bool {
    crate::ffi::callback_active()
}
#[cfg(target_os = "linux")]
const X86: bool = cfg!(target_arch = "x86_64");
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
pub unsafe fn tid() -> u32 {
    #[cfg(target_os = "linux")]
    {
        super::raw(if X86 { 186 } else { 178 }, [0; 6]) as u32
    }
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn pthread_threadid_np(t: usize, id: *mut u64) -> i32;
        }
        let mut id = 0;
        pthread_threadid_np(0, &mut id);
        id as u32
    }
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub extern "C" fn node() -> u64 {
    let mut n = 0;
    unsafe {
        super::raw(309, [0, &raw mut n as usize, 0, 0, 0, 0]);
    }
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
    return_if!(
        dst == 0 || src == 0 || (write && pid != 0),
        -crate::prog::helpers::algorithms::EFAULT
    );
    #[cfg(target_os = "macos")]
    {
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
        return_if!(
            mach_vm_read_overwrite(mach_task_self_, src, size, dst, &mut copied) == 0
                && copied == size,
            0
        );
        -crate::prog::helpers::algorithms::EFAULT
    }
    #[cfg(target_os = "linux")]
    {
        let pid = if pid == 0 {
            (crate::ffi::local_identity() >> 32) as i32
        } else {
            pid
        };
        let (local, remote) = if write { (src, dst) } else { (dst, src) };
        return_if!(
            transfer(pid, &[[local, size]], [remote, size], write) == size,
            0
        );
        -crate::prog::helpers::algorithms::EFAULT
    }
}

// Optional Linux clocks can fail. Return kernel errors without touching errno.
#[cfg(target_os = "linux")]
pub fn optional_clock(id: i32) -> Option<u64> {
    let mut t = [0u64; 2];
    let rc = unsafe {
        super::raw(
            if X86 { 228 } else { 113 },
            [id as usize, t.as_mut_ptr() as usize, 0, 0, 0, 0],
        )
    };
    (rc == 0).then(|| crate::prog::helpers::algorithms::nanos(t))
}
