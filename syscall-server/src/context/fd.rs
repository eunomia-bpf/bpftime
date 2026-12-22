// SPDX-License-Identifier: MIT
//! Each live handle reserves a host descriptor. Links retain their
//! programs, which in turn retain the maps used by their instructions.
use super::*;
use core::sync::atomic::{fence, AtomicU32, AtomicU64};
static DEFERRED: [AtomicU64; 1 << 14] = [const { AtomicU64::new(0) }; 1 << 14];
const DUP_CLOEXEC: i32 = 1030;
pub(super) unsafe fn install() {
    bpftime_fd_hooks(Some(reserve), Some(release), bpftime_is_epoll_handler)
}
unsafe extern "C" fn release(fd: i32) {
    close::call(fd);
}
pub(super) unsafe extern "C" fn reserve(min: i32) -> i32 {
    let mut fd = native(openat::call(
        AT_FDCWD as i32,
        c"/dev/null".as_ptr(),
        CLOEXEC,
        0,
    ));
    if fd >= 0 && fd < min {
        let moved = original(FCNTL, [fd.into(), DUP_CLOEXEC.into(), min.into(), 0, 0, 0]);
        release(fd);
        fd = moved as i32;
    }
    if fd >= 0 && fd as usize >= bpftime_capacity() {
        release(fd);
        return -ENOSPC;
    }
    fd
}
pub(super) unsafe fn create(fd: i32, make: impl FnOnce(i32) -> i32) -> i32 {
    if fd < 0 {
        return fd;
    }
    let rc = make(fd);
    if rc < 0 {
        release(fd)
    }
    rc
}
pub(super) unsafe fn with_fd(make: impl FnOnce(i32) -> i32) -> i32 {
    create(reserve(3), make)
}

unsafe fn dispose(fd: i32) {
    local_epoll::on_close(fd);
    bpftime_close(fd)
}

// Serialize replacement and retrieval of the previous owned inner fd.
static INNER_LOCK: AtomicU32 = AtomicU32::new(0);
unsafe fn owned(fd: i32, key: Ptr) -> i32 {
    bpftime_map_lookup_elem_with_origin(fd, key, false) as i32
}
pub(super) unsafe fn info(fd: i32) -> Result<(MapAttr, Name), i32> {
    let mut attr = zeroed();
    let mut name = null();
    let rc = bpftime_map_get_info(fd, &mut attr, &mut name, null_mut());
    if rc < 0 {
        Err(rc)
    } else {
        Ok((attr, name))
    }
}
unsafe fn outer(fd: i32) -> Option<MapAttr> {
    let (a, _) = info(fd).ok()?;
    matches!(a.ty, 12 | 13).then_some(a)
}
pub(super) unsafe fn change(fd: i32, key: Ptr, value: Option<Ptr>, flags: u64) -> i32 {
    let Some(attr) = outer(fd) else {
        return match value {
            Some(v) => bpftime_map_update_elem(fd, key, v, flags) as i32,
            None => bpftime_map_delete_elem(fd, key) as i32,
        };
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
        if bpftime_is_map_fd(src) == 0 {
            return -EBADF;
        }
        new = with_fd(|to| bpftime_maps_dup(src, to));
        if new < 0 {
            return new;
        }
    }
    let (old, rc) = with_lock(&INNER_LOCK, || {
        let old = owned(fd, key);
        let rc = if value.is_some() {
            bpftime_map_update_elem(fd, key, (&raw mut new).cast(), flags)
        } else {
            bpftime_map_delete_elem(fd, key)
        };
        (old, rc as i32)
    });
    let drop_fd = if rc < 0 { new } else { old };
    if drop_fd > 0 {
        dispose(drop_fd)
    }
    rc
}
unsafe fn release_inner(fd: i32) {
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
        (bpftime_map_apply(fd, 4, prev, key, 0, false) == 0).then(|| owned(fd, key))
    }) {
        prev = key;
        if old > 0 {
            dispose(old)
        }
    }
}
unsafe fn referenced(fd: i32) -> bool {
    bpftime_is_map_referenced_by_prog(fd) != 0
        || (bpftime_is_prog_fd(fd) != 0 && bpf::entries().any(|(prog, _)| prog == fd))
}
pub(super) unsafe fn close_handle(fd: i32) -> i32 {
    if bpftime_global_shm_is_initialized() && local_epoll::close(fd) {
        return native(close::call(fd));
    }
    if !active() {
        return native(close::call(fd));
    }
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
        return native(close::call(fd));
    }
    let program = bpftime_is_prog_fd(fd) != 0;
    let detach = bpf::entry(fd).is_some()
        || (bpftime_is_perf_event_fd(fd) != 0 && bpf::entries().any(|(_, target)| target == fd));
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
unsafe fn reap(programs: bool) {
    for (i, w) in DEFERRED.iter().enumerate() {
        let mut pending = w.load(Relaxed);
        while pending != 0 {
            let m = (i as i32) * 64 + pending.trailing_zeros() as i32;
            let bit = 1u64 << (m & 63);
            if (bpftime_is_prog_fd(m) != 0) == programs
                && !referenced(m)
                && w.fetch_and(!bit, SeqCst) & bit != 0
            {
                release_inner(m);
                dispose(m)
            }
            pending &= pending - 1;
        }
    }
}
pub(super) unsafe fn dup2(fd: i32, to: i32) -> i32 {
    if fd == to {
        let rc = original(FCNTL, [fd.into(), 1, 0, 0, 0, 0]);
        return if rc < 0 { rc as i32 } else { fd };
    }
    dup3(fd, to, 0)
}
unsafe extern "C" fn host_dup3(fd: i32, to: i32, flags: i32, ring: Ptr) -> i32 {
    let rc = original(DUP3, [fd.into(), to.into(), flags.into(), 0, 0, 0]) as i32;
    if rc >= 0 {
        local_epoll::on_replace(to, ring);
    }
    rc
}
pub(super) unsafe fn dup3(fd: i32, to: i32, flags: i32) -> i32 {
    let enabled = active() && !kernel();
    if enabled && bpftime_is_map_fd(fd) != 0 {
        if fd == to || flags & !CLOEXEC != 0 {
            return -EINVAL;
        }
        if to < 0 {
            return -EBADF;
        }
        return bpftime_map_dup3(fd, to, flags, host_dup3);
    }
    let rc = host_dup3(fd, to, flags, null_mut());
    if rc >= 0 && enabled && bpftime_is_map_fd(to) != 0 {
        bpftime_unpublish(to);
    }
    rc
}
pub(super) unsafe fn map_dup(fd: i32, cmd: i32, mut arg: i64) -> Option<i64> {
    if !matches!(cmd, 0 | DUP_CLOEXEC)
        || !init()
        || kernel()
        || bpftime_is_map_fd(fd) == 0
        || !active()
    {
        return None;
    }
    loop {
        let rc = original(FCNTL, [fd.into(), cmd.into(), arg, 0, 0, 0]);
        if rc < 0 {
            return Some(rc);
        }
        let result = create(rc as i32, |to| bpftime_maps_dup(fd, to));
        if result != -EEXIST || rc >= i32::MAX as i64 {
            return Some(result.into());
        }
        arg = rc + 1;
    }
}
pub(super) const MEMFD: i64 = if X86 { 319 } else { 279 };
pub(super) unsafe fn memfd(name: Name, flags: i32) -> i32 {
    let enabled = active();
    let fd = original(MEMFD, [name as i64, flags.into(), 0, 0, 0, 0]);
    if !enabled || !(0..=2).contains(&fd) {
        return fd as i32;
    }
    let moved = original(
        FCNTL,
        [
            fd,
            if flags & 1 != 0 {
                DUP_CLOEXEC.into()
            } else {
                0
            },
            3,
            0,
            0,
            0,
        ],
    );
    release(fd as i32);
    moved as i32
}
