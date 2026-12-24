// SPDX-License-Identifier: MIT
// Only the two fixed-size UAPI records below reach the kernel. Keep the
// unsupported-platform result and the size passed to bpf in one place.
#[cfg(target_os = "linux")]
unsafe fn bpf<T>(cmd: usize, attr: &mut T) -> i64 {
    let p = core::ptr::from_mut(attr);
    unsafe { bpftime_attach_common::linux!(321, 280, cmd, p, size_of::<T>(), 0, 0, 0) as i64 }
}
#[cfg(target_os = "macos")]
unsafe fn bpf<T>(_: usize, _: &mut T) -> i64 {
    -i64::from(super::EBADF)
}

/// BPF_OBJ_GET_INFO_BY_FD: fd @0, length @4, info pointer @8.
/// Only the leading type/id words of bpf_prog_info are needed.
pub fn prog_id(fd: i32) -> Result<i32, i64> {
    #[repr(C)]
    struct Info(i32, u32, u64);
    let mut info = [0i32; 4];
    let mut attr = Info(fd, 16, info.as_mut_ptr() as u64);
    let rc = unsafe { bpf(15, &mut attr) };
    return_if!(rc < 0, Err(rc));
    Ok(info[1])
}

/// BPF_PROG_GET_FD_BY_ID: prog_id @0, next_id @4, open_flags @8.
pub fn prog_fd(id: u32) -> i64 {
    let mut attr = [id, 0, 0];
    for _ in 0..5 {
        // Retry transient EAGAIN at the kernel fd table.
        let fd = unsafe { bpf(13, &mut attr) };
        return_if!(fd != -super::EAGAIN, fd);
    }
    -super::EAGAIN
}
