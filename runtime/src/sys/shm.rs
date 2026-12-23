// SPDX-License-Identifier: MIT
//! Map a POSIX segment at setup. Only the exclusive creator sizes it.
use super::View;
use crate::shm::{lock, segment, session};
use crate::{AsyncRing, AsyncSlot, RuntimeConfig};
use core::ptr;
use core::sync::atomic::{Ordering::*, *};
use lock::ShmLock;
use segment::{Header, MAGIC};
static CREATED: AtomicBool = AtomicBool::new(false);
pub fn created() -> bool {
    CREATED.load(Acquire)
}
static DEVICE: AtomicU64 = AtomicU64::new(0);
static INODE: AtomicU64 = AtomicU64::new(0);
#[cfg(target_os = "linux")]
pub fn unlink_current(name: &[u8]) -> bool {
    let (fd, _) = session::acquire(name, 3);
    return_if!(fd < 0, false);
    let info = unsafe { mapping_info(fd) };
    close(fd);
    info.is_some_and(|(_, dev, ino)| dev == DEVICE.load(Acquire) && ino == INODE.load(Acquire))
        && session::file(name, unlink) == 0
}
static LENGTH: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicPtr<u8> = AtomicPtr::new(ptr::null_mut());
pub fn base() -> *mut u8 {
    BASE.load(Acquire)
}
pub fn state_mapping() -> Option<(*mut u8, usize)> {
    let p = base();
    (!p.is_null()).then(|| (p, LENGTH.load(Acquire)))
}
/// The session owner must keep the mapping live for the entire borrow.
pub(crate) unsafe fn header() -> Option<&'static Header> {
    base().cast::<Header>().as_ref()
}
pub(crate) fn with_mapped<T>(default: T, f: impl FnOnce(View<'_, Header>) -> T) -> T {
    unsafe { View::new(base()) }.map_or(default, f)
}
/// The validated table follows the header. Do not retain it across teardown.
pub(crate) unsafe fn table() -> &'static [AtomicU64] {
    View::<Header>::new(base()).map_or(&[], |h| h.table())
}
impl<'a> View<'a, Header> {
    pub(crate) fn table(&self) -> &'a [AtomicU64] {
        let start = self.offset(size_of::<Header>());
        unsafe { core::slice::from_raw_parts(start.cast(), self.count) }
    }
    // Only aligned words in the arena, never the fixed header or handler table.
    #[inline]
    pub(crate) fn words(&self) -> impl Fn(usize) -> Option<&'a AtomicU64> + '_ {
        let first = self.first;
        let last = self.size - 8 - first;
        move |off| {
            (off.wrapping_sub(first) <= last && off & 7 == 0)
                .then(|| unsafe { super::atom64(self.offset(off).cast()) })
        }
    }
    pub(crate) fn allocate(&self, bytes: usize, align: usize) -> Option<*mut u8> {
        let _guard = self.lock.acquire().ok()?;
        let p = self.offset(self.reserve(bytes, align)?);
        // The checked span is private until its owner publishes the payload.
        unsafe { p.write_bytes(0, bytes) };
        Some(p)
    }
}
/// Requires quiescence, including all borrows, leases and concurrent startup.
pub unsafe fn close_session() {
    let p = BASE.swap(ptr::null_mut(), AcqRel);
    if !p.is_null() {
        munmap(p, LENGTH.load(Acquire));
    }
}
/// Keep session users quiescent until startup completes.
pub(crate) unsafe fn start(mode: i32, name: &[u8], cfg: RuntimeConfig) -> Result<(), i32> {
    return_if!(mode == 2, Ok(()));
    if mode == 0 {
        session::file(name, unlink);
    }
    let access = match mode {
        1 => 2,
        3 => 1,
        _ => 0,
    };
    let (fd, created) = session::acquire(name, access);
    return_if!(fd < 0, Err(fd));
    let rollback = || {
        if created {
            session::file(name, unlink);
        }
        -crate::sys::EINVAL as i32
    };
    let mb = if created { cfg.shm_memory_size } else { 0 };
    let min = size_of::<Header>() + 8;
    let (p, len, dev, ino) = map(fd, (mb as usize) << 20, min).map_err(|_| rollback())?;
    extern "C" {
        fn getpagesize() -> i32;
    }
    let page = getpagesize() as usize;
    let h = p.cast::<Header>();
    // An opener may race the creator. Read only magic before its release.
    let ok = if created {
        create(h, len, page, cfg).is_some()
    } else {
        (*h).magic.load(Acquire) == MAGIC && (*h).valid(len, page) && valid_ring(&*h, p)
    };
    if !ok {
        munmap(p, len);
        return Err(rollback());
    }
    CREATED.store(created, Release);
    DEVICE.store(dev, Release);
    INODE.store(ino, Release);
    LENGTH.store(len, Release);
    BASE.store(p, Release);
    crate::bind_log_ring(&raw mut (*h).log);
    Ok(())
}
unsafe fn create(p: *mut Header, len: usize, page: usize, cfg: RuntimeConfig) -> Option<()> {
    // Openers may already read magic. Write only the unpublished fields.
    (*p).count = (cfg.max_fd_count + 1) & !1;
    (*p).first = segment::layout((*p).count);
    return_if!((*p).first + 8 > len, None);
    (*p).size = len;
    (*p).config = cfg;
    (*p).page = page;
    (*p).cpus = super::platform::bpftime_possible_cpus() as u32;
    let h = View::<Header>::new(p.cast())?;
    return_if!(!h.lock.init() || !h.vcpus().iter().all(|v| v.init()), None);
    let at = h.words();
    at(h.first)?.store(((len - h.first) & !7) as u64, Release);
    let cfg = &h.config;
    let spec = crate::name_bytes(cfg.async_tail_call_rules.as_ptr());
    let mut rules = session::rules(spec).peekable();
    if rules.peek().is_some() {
        let n = 1usize << cfg.async_tail_call_queue_size.clamp(16, 512).ilog2();
        let bytes = cfg.async_tail_call_stack_size as usize;
        let size = AsyncRing::size(n, bytes);
        let r = h.allocate(size, 8)?.cast::<AsyncRing>();
        (*r).init(&h, n as u32, rules);
        let slots = core::slice::from_raw_parts(r.add(1).cast::<AsyncSlot>(), n);
        return_if!(!slots.iter().all(|s| s.lock.init()), None);
        (*p).ring = r.addr() - p.addr();
    }
    (*p).magic.store(MAGIC, Release);
    Some(())
}
// Ring geometry is immutable after publication. Validate once on attach.
unsafe fn valid_ring(h: &Header, p: *mut u8) -> bool {
    let off = h.ring;
    return_if!(off == 0, true);
    let end = h.size - size_of::<AsyncRing>();
    return_if!(off < h.first + 16 || off & 7 != 0 || off > end, false);
    let r = &*p.add(off).cast::<AsyncRing>();
    r.capacity.is_power_of_two()
        && r.mask == r.capacity - 1
        && r.capacity <= 512
        && AsyncRing::size(r.capacity as usize, r.max_stack_bytes as usize) <= h.size - h.ring
}
pub(crate) fn with_ring<T>(default: T, f: impl FnOnce(View<'_, AsyncRing>) -> T) -> T {
    // Both creation and attach establish the full slot and stack extents.
    unsafe { View::new(crate::bpftime_async_ring().cast()) }.map_or(default, f)
}
impl View<'_, AsyncRing> {
    pub(crate) fn slot(&self, i: u32) -> Option<*mut AsyncSlot> {
        let off = AsyncRing::size(i as usize, 0);
        (i < self.capacity).then(|| self.offset(off).cast())
    }
    pub(crate) fn flags(&self, i: u32) -> Option<(&ShmLock, &AtomicU8, &AtomicU8)> {
        let p = self.slot(i)?;
        // Never form a shared reference over a producer's mutable payload.
        unsafe { Some((&(*p).lock, &(*p).frame.ready, &(*p).frame.executing)) }
    }
}
/// Caller owns the corresponding slot lease on this thread.
pub(crate) unsafe fn ring_unlock(i: i32) {
    with_ring((), |r| r.flags(i as u32).map_or((), |(m, ..)| m.release()))
}
/// Caller owns the corresponding vCPU lease on this thread.
pub(crate) unsafe fn release_vcpu(cpu: i32) {
    with_mapped((), |h| lock::release_slot(h.vcpus(), cpu, |m| m.release()))
}
#[cfg(target_os = "linux")]
use super::{helpers::X86, raw};
#[cfg(target_os = "macos")]
extern "C" {
    fn ftruncate(fd: i32, len: i64) -> i32;
    #[cfg_attr(target_arch = "x86_64", link_name = "fstat$INODE64")]
    fn fstat(fd: i32, stat: *mut i64) -> i32;
    pub fn munmap(addr: *mut u8, len: usize) -> i32;
    pub fn close(fd: i32) -> i32;
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
}
// The supported Linux and Darwin ABIs are all LP64.
unsafe fn mapping_info(fd: i32) -> Option<(usize, u64, u64)> {
    let mut stat = [0i64; 18];
    #[cfg(target_os = "macos")]
    let (rc, size) = (fstat(fd, stat.as_mut_ptr()), 12);
    #[cfg(target_os = "linux")]
    let (rc, size) = {
        let args = [fd as usize, stat.as_mut_ptr() as usize, 0, 0, 0, 0];
        (raw(if X86 { 5 } else { 80 }, args), 6) // fstat
    };
    return_if!(rc != 0, None);
    let len = usize::try_from(stat[size]).ok()?;
    Some((len, stat[0] as u64, stat[1] as u64))
}
/// Consume fd, including on failure. A name can become visible before
/// ftruncate and mmap alone would allow SIGBUS on the first header access.
unsafe fn map(fd: i32, create: usize, min: usize) -> Result<(*mut u8, usize, u64, u64), i32> {
    return_if!(fd < 0, Err(-1));
    // Only a confirmed bad size is stale. A transient OS failure is not.
    let result = (|| {
        if create != 0 {
            return_if!(create < min, Err(-1));
            #[cfg(target_os = "linux")]
            let rc = raw(if X86 { 77 } else { 46 }, [fd as usize, create, 0, 0, 0, 0]);
            #[cfg(target_os = "macos")]
            let rc = ftruncate(fd, create as i64);
            return_if!(rc != 0, Err(-1));
        }
        let (len, dev, ino) = mapping_info(fd).ok_or(-1)?;
        return_if!(len == 0 || len < min.max(create), Err(-2));
        #[cfg(target_os = "macos")]
        let p = mmap(ptr::null_mut(), len, 3, 1, fd, 0);
        #[cfg(target_os = "linux")]
        let p = raw(if X86 { 9 } else { 222 }, [0, len, 3, 1, fd as usize, 0]) as *mut u8;
        return_if!(p.is_null() || p.addr() >= (-4095isize) as usize, Err(-1));
        Ok((p, len, dev, ino))
    })();
    close(fd);
    result
}
#[test]
fn reject_unsized_shm_before_mapping() -> Result<(), i32> {
    extern "C" {
        fn dup(fd: i32) -> i32;
    }
    let mut buf = *b"/bpftime-00000000\0";
    let pid = crate::sys::helpers::local_pid();
    for i in 0..8 {
        buf[9 + i] = b"0123456789abcdef"[((pid >> (4 * i)) & 15) as usize];
    }
    unsafe {
        let name = &buf[..buf.len() - 1];
        let (fd, _) = crate::shm::session::acquire(name, 0);
        assert!(fd >= 0);
        #[cfg(target_os = "linux")]
        let (ro, _) = crate::shm::session::acquire(name, 3);
        assert!(crate::bpftime_rs_shm_remove(buf.as_ptr().cast()));
        assert_eq!(map(dup(fd), 0, 1), Err(-2));
        assert_eq!(map(-1, 0, 1), Err(-1));
        let (p, len, ..) = map(dup(fd), 4096, 1)?;
        assert!(len >= 4096);
        #[cfg(target_os = "linux")]
        {
            // A writable shared mapping must fail on a read-only descriptor.
            const FCNTL: usize = if cfg!(target_arch = "x86_64") { 72 } else { 25 };
            const F_GETFD: usize = 1;
            const F_DUPFD_CLOEXEC: usize = 1030;
            let fcntl = |fd: i32, cmd, arg| super::raw(FCNTL, [fd as usize, cmd, arg, 0, 0, 0]);
            // Avoid immediate reuse of the closed fd by parallel tests.
            let high = fcntl(ro, F_DUPFD_CLOEXEC, 128) as i32;
            close(ro);
            assert_eq!(mapping_info(high).map(|m| m.0), Some(len));
            assert_eq!(map(high, 0, 1), Err(-1));
            assert_eq!(fcntl(high, F_GETFD, 0), -(super::EBADF as isize));
        }
        assert_eq!(map(fd, 0, len + 1), Err(-2));
        p.add(4095).write_volatile(1);
        assert_eq!(p.add(4095).read_volatile(), 1);
        munmap(p, len);
    }
    Ok(())
}
#[cfg(target_os = "linux")]
mod linux {
    use super::super::helpers::at;
    use super::{raw, X86};
    use core::ffi::CStr;
    pub fn open(path: &CStr, flags: usize, mode: usize) -> isize {
        unsafe { at(if X86 { 257 } else { 56 }, path, flags | 0o2000000, mode) }
    }
    pub fn segment(path: &CStr, create: bool, ro: bool) -> i32 {
        // O_NOFOLLOW matches shm_open. open() always supplies O_CLOEXEC.
        let nofollow = if cfg!(target_arch = "aarch64") {
            0o100000
        } else {
            0o400000
        };
        let flags = if create { 0o302 } else { 2 * usize::from(!ro) };
        open(path, flags | nofollow, 0o600) as i32
    }
    pub fn unlink(path: &CStr) -> i32 {
        unsafe { at(if X86 { 263 } else { 35 }, path, 0, 0) as i32 }
    }
    pub unsafe fn munmap(p: *mut u8, len: usize) {
        raw(if X86 { 11 } else { 215 }, [p as usize, len, 0, 0, 0, 0]);
    }
    pub fn close(fd: i32) -> i32 {
        unsafe { raw(if X86 { 3 } else { 57 }, [fd as usize, 0, 0, 0, 0, 0]) as i32 }
    }
    const FLOCK: usize = if X86 { 73 } else { 32 };
    // EPERM still denotes a live PID. Only ESRCH permits reclamation.
    pub fn dead(pid: i32) -> bool {
        unsafe { raw(if X86 { 62 } else { 129 }, [pid as usize, 0, 0, 0, 0, 0]) == -3 }
    }
    pub fn lock(name: &[u8], reader: bool) -> i32 {
        flock(name, if reader { 1 | 4 } else { 2 })
    }
    pub const TRY_EXCLUSIVE: usize = 2 | 4; // LOCK_EX | LOCK_NB
    pub fn flock(name: &[u8], op: usize) -> i32 {
        let path = crate::shm::session::lock_path(name.strip_prefix(b"/").unwrap_or(name));
        let path = some_or_return!(CStr::from_bytes_until_nul(&path).ok(), -1);
        let fd = open(path, 0o102, 0o666);
        return_if!(fd < 0, -1);
        unsafe {
            raw(if X86 { 91 } else { 52 }, [fd as usize, 0o666, 0, 0, 0, 0]);
            loop {
                match raw(FLOCK, [fd as usize, op, 0, 0, 0, 0]) {
                    0 => return fd as i32,
                    -4 if op == 2 => continue,
                    _ => break,
                }
            }
        }
        unlock(fd as i32);
        -1
    }
    pub fn unlock(fd: i32) {
        return_if!(fd < 0);
        unsafe { raw(FLOCK, [fd as usize, 8, 0, 0, 0, 0]) };
        close(fd);
    }
}
#[cfg(target_os = "linux")]
pub use linux::*;
#[cfg(target_os = "macos")]
pub fn dead(pid: i32) -> bool {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    unsafe { kill(pid, 0) < 0 && *super::errno() == 3 }
}
#[cfg(target_os = "macos")]
pub fn segment(path: &core::ffi::CStr, create: bool, ro: bool) -> i32 {
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        fn shm_open(path: *const u8, flags: i32, ...) -> i32;
    }
    let flags = if create { 0xa02 } else { 2 * usize::from(!ro) };
    unsafe {
        let fd = shm_open(path.as_ptr().cast(), flags as i32, 0o600u32);
        if fd < 0 {
            -*super::errno()
        } else if fcntl(fd, 2, 1i32) < 0 {
            let e = -*super::errno();
            close(fd);
            e
        } else {
            fd
        }
    }
}
#[cfg(target_os = "macos")]
pub fn unlink(path: &core::ffi::CStr) -> i32 {
    extern "C" {
        fn shm_unlink(path: *const u8) -> i32;
    }
    unsafe { shm_unlink(path.as_ptr().cast()) }
}
