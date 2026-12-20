// SPDX-License-Identifier: MIT
use core::ffi::c_long;
pub type BpfSyscall = unsafe extern "C" fn(c_long, *mut u8, usize) -> c_long;

// Raw bpf() bypasses libc interposition. Encoded userspace prog entries
// never take this path. Preserve the native callback on other Linux arches.
#[inline]
unsafe fn bpf(cmd: i64, attr: *mut u8, size: usize, _call: Option<BpfSyscall>) -> i64 {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let ret: i64;
        core::arch::asm!("syscall", inlateout("rax") 321i64 => ret, in("rdi") cmd,
            in("rsi") attr, in("rdx") size, lateout("rcx") _, lateout("r11") _);
        ret
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        let ret: i64;
        core::arch::asm!("svc #0", inlateout("x0") cmd => ret, in("x1") attr,
            in("x2") size, in("x8") 280usize);
        ret
    }
    #[cfg(all(
        target_os = "linux",
        not(any(target_arch = "x86_64", target_arch = "aarch64"))
    ))]
    {
        _call.map_or(-38, |call| call(cmd as c_long, attr, size) as i64)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (cmd, attr, size);
        -9
    } // EBADF
}

/// BPF_OBJ_GET_INFO_BY_FD: fd @0, length @4, info pointer @8.
/// Only the leading type/id words of bpf_prog_info are needed.
pub unsafe fn prog_id(fd: i32, call: Option<BpfSyscall>) -> Result<i32, i64> {
    #[repr(C)]
    struct Info {
        fd: i32,
        len: u32,
        ptr: u64,
    }
    let mut info = [0i32; 4];
    let mut attr = Info {
        fd,
        len: 16,
        ptr: info.as_mut_ptr() as u64,
    };
    let rc = bpf(15, core::ptr::addr_of_mut!(attr).cast(), 16, call);
    if rc < 0 {
        Err(rc)
    } else {
        Ok(info[1])
    }
}

/// BPF_PROG_GET_FD_BY_ID: prog_id @0, next_id @4, open_flags @8.
pub unsafe fn prog_fd(id: u32, call: Option<BpfSyscall>) -> i64 {
    let mut attr = [id, 0, 0];
    for _ in 0..5 {
        // Retry transient EAGAIN at the kernel fd table.
        let fd = bpf(13, attr.as_mut_ptr().cast(), 12, call);
        if fd != -super::EAGAIN {
            return fd;
        }
    }
    -super::EAGAIN
}
