// SPDX-License-Identifier: MIT

// Use the native Linux ABI on all supported architectures.
unsafe fn bpf(cmd: i64, attr: *mut u8, size: usize) -> i64 {
    #[cfg(target_os = "linux")]
    {
        let nr = if cfg!(target_arch = "x86_64") {
            321
        } else {
            280
        };
        super::raw(nr, [cmd as usize, attr as usize, size, 0, 0, 0]) as i64
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (cmd, attr, size);
        -9
    }
}

/// BPF_OBJ_GET_INFO_BY_FD: fd @0, length @4, info pointer @8.
/// Only the leading type/id words of bpf_prog_info are needed.
pub unsafe fn prog_id(fd: i32) -> Result<i32, i64> {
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
    let rc = bpf(15, core::ptr::addr_of_mut!(attr).cast(), 16);
    if rc < 0 {
        Err(rc)
    } else {
        Ok(info[1])
    }
}

/// BPF_PROG_GET_FD_BY_ID: prog_id @0, next_id @4, open_flags @8.
pub unsafe fn prog_fd(id: u32) -> i64 {
    let mut attr = [id, 0, 0];
    for _ in 0..5 {
        // Retry transient EAGAIN at the kernel fd table.
        let fd = bpf(13, attr.as_mut_ptr().cast(), 12);
        if fd != -super::EAGAIN {
            return fd;
        }
    }
    -super::EAGAIN
}
