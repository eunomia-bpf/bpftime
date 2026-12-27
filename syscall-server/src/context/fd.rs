// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Each live handle reserves a host descriptor. Links retain their
//! programs, which in turn retain the maps used by their instructions.
use super::*;
use bpftime_runtime::sys::abi::F_DUPFD_CLOEXEC as DUP_CLOEXEC;
use core::sync::atomic::{fence, AtomicU64};

static DEFERRED: [AtomicU64; 1 << 14] = [const { AtomicU64::new(0) }; 1 << 14];

// Internal reservations bypass both the preload hooks and the listener.
pub(super) fn release(fd: i32) {
    bpftime_runtime::sys::close(fd);
}
// Only scalar commands are valid here. Other fcntl requests may use pointers.
pub(super) fn fcntl(fd: i32, cmd: i32, arg: i64) -> i32 {
    return_if!(!matches!(cmd, 0 | 1 | DUP_CLOEXEC), -EINVAL);
    return_if!(cmd == 1, io(Io::GetFd(fd)) as i32);
    io(Io::DupFd(fd, cmd == DUP_CLOEXEC, arg)) as i32
}
pub(super) fn relocate(fd: i32, min: i32, cloexec: bool) -> i32 {
    return_if!(fd < 0 || fd >= min, fd);
    let to = io(Io::DupFd(fd, cloexec, min.into())) as i32;
    release(fd);
    to
}
fn bounded(fd: i32, min: i32) -> i32 {
    create(relocate(fd, min, true), |fd| {
        return_if!(fd as usize >= bpftime_capacity(), -ENOSPC);
        fd
    })
}
pub(super) fn reserve(min: i32) -> i32 {
    bounded(io(Io::Open(c"/dev/null", CLOEXEC.into(), 0)) as i32, min)
}
pub(super) fn create(fd: i32, make: impl FnOnce(i32) -> i32) -> i32 {
    return_if!(fd < 0, fd);
    let rc = make(fd);
    (rc < 0).then(|| release(fd));
    rc
}
#[cfg(all(linux_sampler, feature = "bpftime_kernel_user_map"))]
pub(super) fn with_iter_fd(make: impl FnOnce(i32) -> i32) -> i32 {
    let fd = linux::memfd_create(c"bpf_iter", 3).map_or_else(|e| e, linux::OwnedFd::into_raw);
    create(bounded(fd, 3), make)
}
pub(super) fn dispose(fd: i32) {
    local_epoll::on_replace(fd, null_mut());
    bpftime_close(fd)
}
// Direct hooks and notifications both finish bookkeeping locally. A fork
// child must leave the parent's table alone, even with an inherited filter.
pub(super) fn pass_through() -> bool {
    // A plain close or dup must never wait for startup or drain the log.
    STATE.load(Acquire) != 2
        || !bpftime_global_shm_is_initialized()
        || (LISTENER.load(Acquire) >= 3 && getpid() != OWNER.load(Acquire))
}
#[cfg(any(native_tests, feature = "context"))]
pub(crate) fn deferred(fd: i32) -> bool {
    let word = some_or_return!(DEFERRED.get(fd as usize >> 6), false);
    word.load(Acquire) & (1 << (fd & 63)) != 0
}
fn referenced(fd: i32) -> bool {
    (bpftime_is_map_referenced_by_prog(fd) != 0)
        || (is_program(fd) && bpf::entries().any(|(prog, _)| prog == fd))
}
pub(super) fn close_handle(fd: i32, worker: bool) -> i32 {
    let host = || {
        return_if!(worker, bpftime_runtime::sys::close(fd));
        hooks::host_close(fd)
    };
    return_if!(!worker && (fd < 0 || pass_through()), host());
    return_if!(local_epoll::close(fd) || !has_handler(fd, 0), host());
    if let Some(word) = DEFERRED.get(fd as usize >> 6) {
        let bit = 1u64 << (fd & 63);
        return_if!(word.load(Acquire) & bit != 0, -EBADF);
        if referenced(fd) {
            return_if!(word.fetch_or(bit, SeqCst) & bit != 0, -EBADF);
            local_epoll::on_replace(fd, null_mut());
            fence(SeqCst);
            let done = referenced(fd) || word.fetch_and(!bit, SeqCst) & bit == 0;
            return_if!(done, 0);
        }
    }
    let program = is_program(fd);
    let detach = bpf::entry(fd).is_some()
        || (is_perf_event(fd) && bpf::entries().any(|(_, target)| target == fd));
    bpf::release_inner(fd);
    dispose(fd);
    return_if!(!detach && !program, 0);
    fence(SeqCst);
    detach.then(|| reap(true));
    reap(false);
    0
}
fn reap(programs: bool) {
    for (i, w) in DEFERRED.iter().enumerate() {
        let mut pending = w.load(Relaxed);
        while pending != 0 {
            let m = (i as i32) * 64 + pending.trailing_zeros() as i32;
            let bit = 1u64 << (m & 63);
            let live = is_program(m) == programs && !referenced(m);
            if live && w.fetch_and(!bit, SeqCst) & bit != 0 {
                bpf::release_inner(m);
                dispose(m)
            }
            pending &= pending - 1;
        }
    }
}
pub(super) fn dup2(fd: i32, to: i32) -> i32 {
    return_if!(fd != to, dup3(fd, to, 0));
    let rc = fcntl(fd, 1, 0);
    return_if!(rc < 0, rc);
    fd
}
// A runtime dup already hid its destination. Only a host dup leaves a live map.
fn host_dup3(fd: i32, to: i32, flags: i32, ring: Ptr) -> i32 {
    let rc = io(Io::Dup3(fd, to, flags)) as i32;
    return_if!(rc < 0, rc);
    local_epoll::on_replace(to, ring);
    (!kernel() && is_map(to)).then(|| bpftime_unpublish(to));
    rc
}
pub(super) fn dup3(fd: i32, to: i32, flags: i32) -> i32 {
    return_if!(pass_through(), io(Io::Dup3(fd, to, flags)) as i32);
    if !kernel() && is_map(fd) {
        return_if!(fd == to || flags & !CLOEXEC != 0, -EINVAL);
        return_if!(to < 0, -EBADF);
        return bpftime_map_dup3(fd, to, flags, host_dup3);
    }
    host_dup3(fd, to, flags, null_mut())
}
pub(super) fn dup(fd: i32, args: Option<(i32, i64)>) -> Option<i32> {
    matches!(args, None | Some((0 | DUP_CLOEXEC, _))).then_some(())?;
    return_if!(kernel() || pass_through() || !is_map(fd), None);
    let (cmd, mut min) = args.unwrap_or_default();
    loop {
        // A deferred handle can occupy a free host fd. Only retry a collision,
        // keeping plain dup independent of F_DUPFD on the first attempt.
        let to = match args {
            None if min == 0 => io(Io::Dup1(fd)) as i32,
            _ => fcntl(fd, cmd, min),
        };
        let rc = create(to, |to| maps_dup(fd, to));
        return_if!(rc != -EEXIST || !(0..i32::MAX).contains(&to), Some(rc));
        min = i64::from(to) + 1;
    }
}
