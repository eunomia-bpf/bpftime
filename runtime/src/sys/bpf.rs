// SPDX-License-Identifier: MIT
#[cfg(target_os = "linux")]
const SYS_BPF: usize = if cfg!(target_arch = "x86_64") {
    321
} else {
    280
};

/// BPF_OBJ_GET_INFO_BY_FD: fd @0, length @4, info pointer @8.
/// Only the leading type/id words of bpf_prog_info are needed.
#[cfg(target_os = "linux")]
pub fn prog_id(fd: i32) -> Result<i32, i64> {
    #[repr(C)]
    struct Info(i32, u32, u64);
    let mut info = [0i32; 4];
    let mut attr = Info(fd, 16, info.as_mut_ptr() as u64);
    let addr = &raw mut attr as usize;
    let rc = unsafe { super::raw(SYS_BPF, [15, addr, 16, 0, 0, 0]) };
    return_if!(rc < 0, Err(rc as i64));
    Ok(info[1])
}

/// BPF_PROG_GET_FD_BY_ID: prog_id @0, next_id @4, open_flags @8.
#[cfg(target_os = "linux")]
pub fn prog_fd(id: u32) -> i64 {
    let mut attr = [id, 0, 0];
    let addr = attr.as_mut_ptr() as usize;
    for _ in 0..5 {
        // Retry transient EAGAIN at the kernel fd table.
        let fd = unsafe { super::raw(SYS_BPF, [13, addr, 12, 0, 0, 0]) } as i64;
        return_if!(fd != -super::EAGAIN, fd);
    }
    -super::EAGAIN
}

#[cfg(target_os = "macos")]
pub fn prog_id(_: i32) -> Result<i32, i64> {
    Err(-i64::from(super::EBADF))
}
#[cfg(target_os = "macos")]
pub fn prog_fd(_: u32) -> i64 {
    -i64::from(super::EBADF)
}
