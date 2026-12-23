// SPDX-License-Identifier: MIT
//! Each live handle reserves a host descriptor. Links retain their
//! programs, which in turn retain the maps used by their instructions.
use super::*;
use core::sync::atomic::{fence, AtomicU32, AtomicU64};
static DEFERRED: [AtomicU64; 1 << 14] = [const { AtomicU64::new(0) }; 1 << 14];
const DUP_CLOEXEC: i32 = 1030;
pub(super) fn release(fd: i32) {
    host_close(fd);
}
fn host_close(fd: i32) -> i32 {
    unsafe { close::call(fd) }
}
// Only scalar commands are valid here. Other fcntl requests may use pointers.
pub(super) fn fcntl(fd: i32, cmd: i32, arg: i64) -> i32 {
    match cmd {
        0 | 1 | DUP_CLOEXEC => unsafe {
            original(FCNTL, [fd.into(), cmd.into(), arg, 0, 0, 0]) as i32
        },
        _ => -EINVAL,
    }
}
#[forbid(unsafe_code)]
pub(super) fn relocate(fd: i32, min: i32, cloexec: bool) -> i32 {
    if fd < 0 || fd >= min {
        return fd;
    }
    let moved = fcntl(fd, if cloexec { DUP_CLOEXEC } else { 0 }, min.into());
    release(fd);
    moved
}
pub(super) fn reserve(min: i32) -> i32 {
    let path = c"/dev/null".as_ptr();
    let fd = unsafe { native(openat::call(AT_FDCWD as i32, path, CLOEXEC, 0)) };
    let fd = relocate(fd, min, true);
    if fd >= 0 && fd as usize >= bpftime_capacity() {
        release(fd);
        return -ENOSPC;
    }
    fd
}
pub(super) fn create(fd: i32, make: impl FnOnce(i32) -> i32) -> i32 {
    if fd < 0 {
        return fd;
    }
    let rc = make(fd);
    if rc < 0 {
        release(fd);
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
        if rc != -EEXIST || !(0..i32::MAX).contains(&fd) {
            return rc;
        }
        min = i64::from(fd) + 1;
    }
}

fn dispose(fd: i32) {
    local_epoll::on_close(fd);
    unsafe { bpftime_close(fd) }
}

// Serialize replacement and retrieval of the previous owned inner fd.
static INNER_LOCK: AtomicU32 = AtomicU32::new(0);
pub(super) fn info(fd: i32) -> Result<(MapAttr, Name), i32> {
    let mut name = null();
    let mut attr = MapAttr::default();
    let rc = unsafe { bpftime_map_get_info(fd, &mut attr, &mut name, null_mut()) };
    (rc >= 0).then_some((attr, name)).ok_or(rc)
}
fn outer(fd: i32) -> Option<MapAttr> {
    let (a, _) = info(fd).ok()?;
    matches!(a.ty, 12 | 13).then_some(a)
}
pub(super) unsafe fn change(fd: i32, key: Ptr, value: Option<Ptr>, flags: u64) -> i32 {
    let apply = |value: Option<Ptr>| match value {
        Some(v) => bpftime_map_update_elem(fd, key.cast(), v.cast(), flags) as i32,
        None => bpftime_map_delete_elem_with_origin(fd, key.cast(), true) as i32,
    };
    let Some(attr) = outer(fd) else {
        return apply(value);
    };
    let mut new = 0;
    if let Some(value) = value {
        if attr.flags & 8 != 0 {
            return -1;
        }
        if attr.ty == 12 && flags != 0 {
            return -EINVAL;
        }
        if value.is_null() {
            return -EFAULT;
        }
        let src = value.cast::<i32>().read_unaligned();
        if !is_map(src) {
            return -EBADF;
        }
        new = with_fd(|to| maps_dup(src, to));
        if new < 0 {
            return new;
        }
    }
    let (old, rc) = with_lock(&INNER_LOCK, || {
        let old = bpftime_map_lookup_elem_with_origin(fd, key.cast(), false) as i32;
        let replacement = value.map(|_| (&raw mut new).cast());
        (old, apply(replacement))
    });
    let drop_fd = if rc < 0 { new } else { old };
    if drop_fd > 0 {
        dispose(drop_fd)
    }
    rc
}
fn release_inner(fd: i32) {
    let Some(attr) = outer(fd) else { return };
    if bpftime_map_refs(fd) != 1 {
        return;
    }
    let mut stack = [0u8; 512];
    let size = attr.key_size as usize;
    let buf;
    let key = if size > stack.len() {
        let Ok(mem) = Buffer::new(size) else { return };
        buf = mem;
        buf.0
    } else {
        stack.as_mut_ptr().cast()
    };
    let mut prev = null_mut();
    while let Some(old) = with_lock(&INNER_LOCK, || {
        // Both cursors use the key-sized storage above.
        unsafe {
            (bpftime_map_apply(fd, 4, prev, key.cast(), 0, false) == 0)
                .then(|| bpftime_map_lookup_elem_with_origin(fd, key.cast(), false) as i32)
        }
    }) {
        prev = key.cast();
        if old > 0 {
            dispose(old)
        }
    }
}
fn referenced(fd: i32) -> bool {
    (unsafe { bpftime_is_map_referenced_by_prog(fd) } != 0)
        || (is_program(fd) && bpf::entries().any(|(prog, _)| prog == fd))
}
#[forbid(unsafe_code)]
pub(super) fn close_handle(fd: i32) -> i32 {
    if (bpftime_global_shm_is_initialized() && local_epoll::close(fd)) || !active() {
        return native(host_close(fd));
    }
    #[cfg(all(
        feature = "bpftime_kernel_user_map",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    bpftime_bpf_iter::close(fd);
    if let Some(word) = DEFERRED.get(fd as usize >> 6) {
        let bit = 1u64 << (fd & 63);
        if word.load(Acquire) & bit != 0 {
            return -EBADF;
        }
        if referenced(fd) {
            local_epoll::on_close(fd);
            if word.fetch_or(bit, SeqCst) & bit != 0 {
                return -EBADF;
            }
            fence(SeqCst);
            if referenced(fd) || word.fetch_and(!bit, SeqCst) & bit == 0 {
                return 0;
            }
        }
    }
    if bpftime_handler(fd, 0).is_null() {
        return native(host_close(fd));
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
#[forbid(unsafe_code)]
pub(super) fn dup2(fd: i32, to: i32) -> i32 {
    if fd == to {
        let rc = fcntl(fd, 1, 0);
        return if rc < 0 { rc } else { fd };
    }
    dup3(fd, to, 0)
}
fn host_dup3(fd: i32, to: i32, flags: i32, ring: Ptr) -> i32 {
    let args = [fd.into(), to.into(), flags.into(), 0, 0, 0];
    let rc = unsafe { original(DUP3, args) } as i32;
    if rc >= 0 {
        local_epoll::on_replace(to, ring);
    }
    rc
}
pub(super) fn dup3(fd: i32, to: i32, flags: i32) -> i32 {
    let enabled = active() && !kernel();
    if enabled && is_map(fd) {
        if fd == to || flags & !CLOEXEC != 0 {
            return -EINVAL;
        }
        if to < 0 {
            return -EBADF;
        }
        return unsafe { bpftime_map_dup3(fd, to, flags, host_dup3) };
    }
    let rc = host_dup3(fd, to, flags, null_mut());
    if rc >= 0 && enabled && is_map(to) {
        unsafe { bpftime_unpublish(to) };
    }
    rc
}
pub(super) fn map_dup(fd: i32, cmd: i32, arg: i64) -> Option<i64> {
    if !matches!(cmd, 0 | DUP_CLOEXEC) || !init() || kernel() || !is_map(fd) || !active() {
        return None;
    }
    let acquire = |min| fcntl(fd, cmd, min);
    Some(create_available(arg, acquire, |to| unsafe { maps_dup(fd, to) }).into())
}
pub(super) const MEMFD: i64 = if X86 { 319 } else { 279 };
