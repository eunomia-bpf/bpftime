// SPDX-License-Identifier: MIT
//! Each live handle reserves a host descriptor. Links retain their
//! programs, which in turn retain the maps used by their instructions.
use super::*;
use core::sync::atomic::{fence, AtomicU64};
static DEFERRED: [AtomicU64; 1 << 14] = [const { AtomicU64::new(0) }; 1 << 14];
const DUP_CLOEXEC: i32 = 1030;

// Reservations must close through the original libc entry, just like release.
pub(super) fn release(fd: i32) {
    unsafe { close::call(fd) };
}
// Only scalar commands are valid here. Other fcntl requests may use pointers.
pub(super) fn fcntl(fd: i32, cmd: i32, arg: i64) -> i32 {
    return_if!(!matches!(cmd, 0 | 1 | DUP_CLOEXEC), -EINVAL);
    unsafe { original(FCNTL, [fd.into(), cmd.into(), arg, 0, 0, 0]) as i32 }
}
pub(super) fn relocate(fd: i32, min: i32, cloexec: bool) -> i32 {
    return_if!(fd < 0 || fd >= min, fd);
    let to = fcntl(fd, if cloexec { DUP_CLOEXEC } else { 0 }, min.into());
    release(fd);
    to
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
    let rc = make(fd);
    return_if!(rc >= 0, rc);
    release(fd);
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

fn dispose(fd: i32) {
    local_epoll::on_replace(fd, null_mut());
    bpftime_close(fd)
}

// Serialize replacement and retrieval of the previous owned inner fd.
// The guard never spans disposal, which can re-enter descriptor handling.
static INNER_LOCK: AtomicU32 = AtomicU32::new(0);

fn outer(fd: i32) -> Option<MapAttr> {
    handler_fields(fd, 1, |h| h.attr).filter(|a| matches!(a.ty, 12 | 13))
}
pub(super) unsafe fn change(fd: i32, key: *const u8, value: Option<*mut u8>, flags: u64) -> i32 {
    let op = if value.is_some() { 1 } else { 2 };
    let apply = |v: *mut u8| unsafe { bpftime_map_apply(fd, op, key, v, flags, true) as i32 };
    let attr = some_or_return!(outer(fd), apply(value.unwrap_or_default()));
    let mut new = 0;
    if let Some(value) = value {
        return_if!(attr.flags & 8 != 0, -1);
        return_if!(attr.ty == 12 && flags != 0, -EINVAL);
        return_if!(value.is_null(), -EFAULT);
        let src = unsafe { value.cast::<i32>().read_unaligned() };
        return_if!(!is_map(src), -EBADF);
        // Both duplication paths reserve the destination before installing a map.
        new = with_fd(|to| maps_dup(src, to));
        return_if!(new < 0, new);
    }
    let replacement = value.map_or(null_mut(), |_| (&raw mut new).cast());
    let guard = lock(&INNER_LOCK, 1);
    let old = unsafe { bpftime_map_lookup_elem_with_origin(fd, key, false) } as i32;
    let rc = apply(replacement);
    drop(guard);
    dispose_inner(if rc < 0 { new } else { old });
    rc
}
fn dispose_inner(fd: i32) {
    return_if!(fd <= 0);
    dispose(fd)
}
fn release_inner(fd: i32) {
    let Some(attr) = outer(fd) else { return };
    return_if!(bpftime_map_refs(fd) != 1);
    let mut stack = [0u8; 512];
    let size = attr.key_size as usize;
    let len = if size > stack.len() { size } else { 0 };
    let Ok(buf) = buffer(len) else { return };
    let key = buf.as_ref().map_or(stack.as_mut_ptr(), |m| m.as_ptr());
    let mut prev = null_mut();
    // Both cursors use the key-sized storage above.
    loop {
        let guard = lock(&INNER_LOCK, 1);
        return_if!(unsafe { bpftime_map_apply(fd, 4, prev, key, 0, false) } != 0);
        let old = unsafe { bpftime_map_lookup_elem_with_origin(fd, key, false) } as i32;
        drop(guard);
        prev = key;
        dispose_inner(old);
    }
}
// A filtered thread delegates descriptor bookkeeping to the notification
// worker. Threads that predate filter installation still handle it locally.
pub(super) fn pass_through() -> bool {
    // A plain close or dup must never wait for startup or drain the log.
    return_if!(STATE.load(Acquire) != 2, true);
    return_if!(!bpftime_global_shm_is_initialized(), true);
    return_if!(LISTENER.load(Acquire).cast_signed() < 0, false);
    // Threads predating installation still see the real pid. The filter
    // answers this tagged getpid locally, including on inheriting threads.
    let pid = unsafe { raw(GETPID, FILTER_PROBE, 0, 0, 0, 0, 0) };
    pid != i64::from(OWNER.load(Acquire))
}
#[cfg(any(native_tests, feature = "context"))]
pub(crate) fn deferred(fd: i32) -> bool {
    let word = some_or_return!(DEFERRED.get(fd as usize >> 6), false);
    word.load(Acquire) & (1 << (fd & 63)) != 0
}
fn referenced(fd: i32) -> bool {
    (unsafe { bpftime_is_map_referenced_by_prog(fd) } != 0)
        || (is_program(fd) && bpf::entries().any(|(prog, _)| prog == fd))
}
// A worker already owns the operation. Only a direct caller can delegate
// it back to the filter. A plain close or dup never starts the session.
pub(super) fn close_handle(fd: i32, worker: bool) -> i32 {
    let host = || native(unsafe { close::call(fd) });
    return_if!(!worker && (fd < 0 || pass_through()), host());
    #[cfg(all(linux_sampler, feature = "bpftime_kernel_user_map"))]
    bpftime_bpf_iter::close(fd);
    return_if!(local_epoll::close(fd) || !has_handler(fd, 0), host());
    if let Some(word) = DEFERRED.get(fd as usize >> 6) {
        let bit = 1u64 << (fd & 63);
        return_if!(word.load(Acquire) & bit != 0, -EBADF);
        if referenced(fd) {
            return_if!(word.fetch_or(bit, SeqCst) & bit != 0, -EBADF);
            local_epoll::on_replace(fd, null_mut());
            fence(SeqCst);
            return_if!(referenced(fd) || word.fetch_and(!bit, SeqCst) & bit == 0, 0);
        }
    }
    let program = is_program(fd);
    let detach = bpf::entry(fd).is_some()
        || (is_perf_event(fd) && bpf::entries().any(|(_, target)| target == fd));
    release_inner(fd);
    dispose(fd);
    return_if!(!detach && !program, 0);
    fence(SeqCst);
    if detach {
        reap(true);
    }
    reap(false);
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
pub(super) fn dup2(fd: i32, to: i32, worker: bool) -> i32 {
    return_if!(fd != to, dup3(fd, to, 0, worker));
    let rc = fcntl(fd, 1, 0);
    return_if!(rc < 0, rc);
    fd
}
fn host_dup3(fd: i32, to: i32, flags: i32, ring: Ptr) -> i32 {
    let rc = replace(fd, to, flags);
    return_if!(rc < 0, rc);
    // A runtime dup already hid its destination. Only a host dup leaves a live map.
    local_epoll::on_replace(to, ring);
    if !kernel() && is_map(to) {
        bpftime_unpublish(to);
    }
    rc
}
fn replace(fd: i32, to: i32, flags: i32) -> i32 {
    unsafe { original(DUP3, [fd.into(), to.into(), flags.into(), 0, 0, 0]) as i32 }
}
pub(super) fn dup3(fd: i32, to: i32, flags: i32, worker: bool) -> i32 {
    return_if!(!worker && pass_through(), replace(fd, to, flags));
    if !kernel() && is_map(fd) {
        return_if!(fd == to || flags & !CLOEXEC != 0, -EINVAL);
        return_if!(to < 0, -EBADF);
        return unsafe { bpftime_map_dup3(fd, to, flags, host_dup3) };
    }
    host_dup3(fd, to, flags, null_mut())
}
pub(super) fn dup(fd: i32, args: Option<(i32, i64)>, worker: bool) -> Option<i32> {
    matches!(args, None | Some((0 | DUP_CLOEXEC, _))).then_some(())?;
    return_if!(!worker && (kernel() || pass_through()), None);
    let (cmd, arg) = args.unwrap_or_default();
    // Only a map slot collision can require a higher floor for plain dup.
    let acquire = |min| match args {
        None if min == 0 => unsafe { original(DUP, [fd.into(), 0, 0, 0, 0, 0]) as i32 },
        _ => fcntl(fd, cmd, min),
    };
    return_if!(kernel() || !is_map(fd), Some(acquire(arg)));
    let install = |to| maps_dup(fd, to);
    Some(create_available(arg, acquire, install))
}
pub(super) const MEMFD: i64 = if X86 { 319 } else { 279 };
