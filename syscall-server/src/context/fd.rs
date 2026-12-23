// SPDX-License-Identifier: MIT
//! Each live handle reserves a host descriptor. Links retain their
//! programs, which in turn retain the maps used by their instructions.
use super::*;
use core::sync::atomic::{fence, AtomicU32, AtomicU64};
static DEFERRED: [AtomicU64; 1 << 14] = [const { AtomicU64::new(0) }; 1 << 14];
const DUP_CLOEXEC: i32 = 1030;
// Reservations must close through the original libc entry, just like release.
struct Reserved(i32);
impl Drop for Reserved {
    fn drop(&mut self) {
        host_close(self.0);
    }
}
pub(super) fn release(fd: i32) {
    drop(Reserved(fd));
}
fn host_close(fd: i32) -> i32 {
    unsafe { close::call(fd) }
}
// Only scalar commands are valid here. Other fcntl requests may use pointers.
pub(super) fn fcntl(fd: i32, cmd: i32, arg: i64) -> i32 {
    return_if!(!matches!(cmd, 0 | 1 | DUP_CLOEXEC), -EINVAL);
    unsafe { original(FCNTL, [fd.into(), cmd.into(), arg, 0, 0, 0]) as i32 }
}
pub(super) fn relocate(fd: i32, min: i32, cloexec: bool) -> i32 {
    return_if!(fd < 0 || fd >= min, fd);
    let fd = Reserved(fd);
    fcntl(fd.0, if cloexec { DUP_CLOEXEC } else { 0 }, min.into())
}
pub(super) fn reserve(min: i32) -> i32 {
    let fd = native(unsafe { openat::call(AT_FDCWD as i32, c"/dev/null".as_ptr(), CLOEXEC, 0) });
    create(relocate(fd, min, true), |fd| {
        return_if!(fd as usize >= bpftime_capacity(), -ENOSPC);
        fd
    })
}
pub(super) fn create(fd: i32, make: impl FnOnce(i32) -> i32) -> i32 {
    return_if!(fd < 0, fd);
    let fd = Reserved(fd);
    let rc = make(fd.0);
    if rc >= 0 {
        core::mem::forget(fd);
    }
    rc
}
pub(super) fn with_fd(make: impl FnOnce(i32) -> i32) -> i32 {
    create(reserve(3), make)
}

// A deferred handle may still occupy the runtime slot for a free host fd.
// Advance the lower bound on collision instead of holding spare descriptors.
pub(super) fn create_available(
    mut min: i64,
    acquire: impl Fn(i64) -> i32,
    make: impl Fn(i32) -> i32,
) -> i32 {
    loop {
        let fd = acquire(min);
        let rc = create(fd, &make);
        return_if!(rc != -EEXIST || !(0..i32::MAX).contains(&fd), rc);
        min = i64::from(fd) + 1;
    }
}

// Both callers hold a new reservation for the destination.
fn duplicate_map(src: i32, to: i32) -> i32 {
    unsafe { maps_dup(src, to) }
}

fn dispose(fd: i32) {
    local_epoll::on_close(fd);
    unsafe { bpftime_close(fd) }
}

// Serialize replacement and retrieval of the previous owned inner fd.
static INNER_LOCK: AtomicU32 = AtomicU32::new(0);
fn outer(fd: i32) -> Option<MapAttr> {
    let (a, _) = map_info(fd).ok()?;
    matches!(a.ty, 12 | 13).then_some(a)
}
pub(super) unsafe fn change(fd: i32, key: *const u8, value: Option<*mut u8>, flags: u64) -> i32 {
    let apply = |value: Option<*mut u8>| unsafe {
        match value {
            Some(v) => bpftime_map_update_elem(fd, key, v, flags) as i32,
            None => bpftime_map_delete_elem_with_origin(fd, key, true) as i32,
        }
    };
    let attr = some_or_return!(outer(fd), apply(value));
    let mut new = 0;
    if let Some(value) = value {
        return_if!(attr.flags & 8 != 0, -1);
        return_if!(attr.ty == 12 && flags != 0, -EINVAL);
        return_if!(value.is_null(), -EFAULT);
        let src = unsafe { value.cast::<i32>().read_unaligned() };
        return_if!(!is_map(src), -EBADF);
        new = with_fd(|to| duplicate_map(src, to));
        return_if!(new < 0, new);
    }
    let (old, rc) = with_lock(&INNER_LOCK, || {
        let old = unsafe { bpftime_map_lookup_elem_with_origin(fd, key, false) } as i32;
        let replacement = value.map(|_| (&raw mut new).cast());
        (old, apply(replacement))
    });
    dispose_inner(if rc < 0 { new } else { old });
    rc
}
fn dispose_inner(fd: i32) {
    if fd > 0 {
        dispose(fd);
    }
}
fn release_inner(fd: i32) {
    let Some(attr) = outer(fd) else { return };
    return_if!(bpftime_map_refs(fd) != 1);
    let mut stack = [0u8; 512];
    let size = attr.key_size as usize;
    let buf = (size > stack.len()).then(|| Buffer::new(size)).transpose();
    let Ok(buf) = buf else { return };
    let key = buf.as_ref().map_or(stack.as_mut_ptr(), |mem| mem.0.cast());
    let mut prev = null_mut();
    while let Some(old) = with_lock(&INNER_LOCK, || {
        // Both cursors use the key-sized storage above.
        unsafe {
            (bpftime_map_apply(fd, 4, prev, key, 0, false) == 0)
                .then(|| bpftime_map_lookup_elem_with_origin(fd, key, false) as i32)
        }
    }) {
        prev = key;
        dispose_inner(old);
    }
}
// A filtered thread delegates descriptor bookkeeping to the notification
// worker. Threads that predate filter installation still handle it locally.
pub(super) fn pass_through() -> bool {
    // A plain close or dup must never wait for startup or drain the log.
    if STATE.load(Acquire) != 2 || !bpftime_global_shm_is_initialized() {
        return true;
    }
    if LISTENER.load(Acquire) >= 0 {
        // Threads predating installation still see the real pid. The filter
        // answers this tagged getpid locally, including on inheriting threads.
        let pid = unsafe { raw(GETPID, FILTER_PROBE, 0, 0, 0, 0, 0) };
        return pid != i64::from(utils::OWNER.load(Acquire));
    }
    false
}
fn referenced(fd: i32) -> bool {
    (unsafe { bpftime_is_map_referenced_by_prog(fd) } != 0)
        || (is_program(fd) && bpf::entries().any(|(prog, _)| prog == fd))
}
pub(super) fn close_handle(fd: i32) -> i32 {
    return_if!(pass_through(), native(host_close(fd)));
    close_local(fd)
}
pub(crate) fn close_local(fd: i32) -> i32 {
    #[cfg(all(
        feature = "bpftime_kernel_user_map",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    bpftime_bpf_iter::close(fd);
    if local_epoll::close(fd) || !has_handler(fd, 0) {
        return native(host_close(fd));
    }
    if let Some(word) = DEFERRED.get(fd as usize >> 6) {
        let bit = 1u64 << (fd & 63);
        return_if!(word.load(Acquire) & bit != 0, -EBADF);
        if referenced(fd) {
            local_epoll::on_close(fd);
            return_if!(word.fetch_or(bit, SeqCst) & bit != 0, -EBADF);
            fence(SeqCst);
            return_if!(referenced(fd) || word.fetch_and(!bit, SeqCst) & bit == 0, 0);
        }
    }
    let program = is_program(fd);
    let detach = bpf::entry(fd).is_some()
        || (is_perf_event(fd) && bpf::entries().any(|(_, target)| target == fd));
    release_inner(fd);
    dispose(fd);
    if detach || program {
        fence(SeqCst);
        if detach {
            reap(true);
        }
        reap(false);
    }
    0
}
fn reap(programs: bool) {
    for (i, w) in DEFERRED.iter().enumerate() {
        let mut pending = w.load(Relaxed);
        while pending != 0 {
            let m = (i as i32) * 64 + pending.trailing_zeros() as i32;
            let bit = 1u64 << (m & 63);
            if is_program(m) == programs && !referenced(m) && w.fetch_and(!bit, SeqCst) & bit != 0 {
                release_inner(m);
                dispose(m)
            }
            pending &= pending - 1;
        }
    }
}
pub(super) fn dup2(fd: i32, to: i32) -> i32 {
    if fd == to {
        let rc = fcntl(fd, 1, 0);
        return if rc < 0 { rc } else { fd };
    }
    dup3(fd, to, 0)
}
#[cfg(all(
    feature = "bpftime_kernel_user_map",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn same_file(fd: i32, to: i32) -> Option<bool> {
    // Separate opens of /dev/null share an inode. Only accept a confirmed match.
    const KCMP: i64 = if X86 { 312 } else { 272 };
    const KCMP_FILE: i64 = 0;
    let pid = i64::from(getpid());
    let rc = unsafe { raw(KCMP, pid, pid, KCMP_FILE, fd.into(), to.into(), 0) };
    (rc >= 0).then_some(rc == 0)
}
#[cfg(all(
    feature = "bpftime_kernel_user_map",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn separate_opens_are_not_aliases() {
    use std::{fs::File, os::fd::AsRawFd};
    let a = File::open("/dev/null").unwrap();
    let b = File::open("/dev/null").unwrap();
    let copy = a.try_clone().unwrap();
    let compare = |fd| same_file(a.as_raw_fd(), fd);
    assert_eq!(compare(-1), None);
    // A sandbox may deny kcmp even within the current process.
    assert!(matches!(
        (compare(b.as_raw_fd()), compare(copy.as_raw_fd())),
        (Some(false), Some(true)) | (None, None)
    ));
}
fn host_dup3(fd: i32, to: i32, flags: i32, ring: Ptr) -> i32 {
    let dup = || replace(fd, to, flags);
    #[cfg(all(
        feature = "bpftime_kernel_user_map",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    let dup = || bpftime_bpf_iter::replace(fd, to, dup, || same_file(fd, to));
    let rc = dup();
    if rc >= 0 {
        local_epoll::on_replace(to, ring);
    }
    rc
}
fn replace(fd: i32, to: i32, flags: i32) -> i32 {
    unsafe { original(DUP3, [fd.into(), to.into(), flags.into(), 0, 0, 0]) as i32 }
}
pub(super) fn dup3(fd: i32, to: i32, flags: i32) -> i32 {
    return_if!(pass_through(), replace(fd, to, flags));
    dup3_local(fd, to, flags)
}
pub(crate) fn dup3_local(fd: i32, to: i32, flags: i32) -> i32 {
    let enabled = !kernel();
    if enabled && is_map(fd) {
        return_if!(fd == to || flags & !CLOEXEC != 0, -EINVAL);
        return_if!(to < 0, -EBADF);
        return unsafe { bpftime_map_dup3(fd, to, flags, host_dup3) };
    }
    let rc = host_dup3(fd, to, flags, null_mut());
    if rc >= 0 && enabled && is_map(to) {
        unsafe { bpftime_unpublish(to) };
    }
    rc
}
pub(super) fn dup(fd: i32, fcntl_args: Option<(i32, i64)>) -> Option<i64> {
    if !matches!(fcntl_args, None | Some((0 | DUP_CLOEXEC, _))) {
        return None;
    }
    (!kernel() && !pass_through()).then(|| dup_local(fd, fcntl_args).into())
}
pub(crate) fn dup_local(fd: i32, fcntl_args: Option<(i32, i64)>) -> i32 {
    let (cmd, arg) = fcntl_args.unwrap_or((0, 0));
    // Only a map slot collision can require a higher floor for plain dup.
    let acquire = |min| {
        if fcntl_args.is_none() && min == 0 {
            unsafe { original(DUP, [fd.into(), 0, 0, 0, 0, 0]) as i32 }
        } else {
            fcntl(fd, cmd, min)
        }
    };
    if !kernel() && is_map(fd) {
        return create_available(arg, acquire, |to| duplicate_map(fd, to));
    }
    #[cfg(all(
        feature = "bpftime_kernel_user_map",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    let acquire = |min| bpftime_bpf_iter::duplicate(fd, || acquire(min), release, same_file);
    acquire(arg)
}
pub(super) const MEMFD: i64 = if X86 { 319 } else { 279 };
