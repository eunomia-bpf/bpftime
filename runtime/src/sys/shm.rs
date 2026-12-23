// SPDX-License-Identifier: MIT
//! Map a POSIX segment at setup. Only the exclusive creator sizes it.
use super::{span, View};
use crate::map::Data;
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
    let info = Fd(fd).info();
    info.is_some_and(|(_, dev, ino)| dev == DEVICE.load(Acquire) && ino == INODE.load(Acquire))
        && session::file(name, unlink) == 0
}
static LENGTH: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicPtr<u8> = AtomicPtr::new(ptr::null_mut());
pub fn base() -> Data {
    BASE.load(Acquire)
}
pub fn state_mapping() -> Option<(Data, usize)> {
    let p = base();
    (!p.is_null()).then(|| (p, LENGTH.load(Acquire)))
}
/// Relative payloads cannot wrap into the fixed header or slot table.
#[inline]
pub(crate) fn payload<T>(off: usize, len: usize) -> Option<*mut T> {
    with_mapped(None, |h| {
        return_if!(off < h.first + 16, None);
        span(h.offset(0), LENGTH.load(Acquire), off, len)
    })
}
/// The session owner must keep the mapping live for the entire borrow.
pub(crate) unsafe fn header() -> Option<&'static Header> {
    unsafe { base().cast::<Header>().as_ref() }
}
pub(crate) fn with_mapped<T>(default: T, f: impl FnOnce(View<'_, Header>) -> T) -> T {
    unsafe { View::from_region(base(), LENGTH.load(Acquire), 0) }.map_or(default, f)
}
/// The validated table follows the header. Do not retain it across teardown.
pub(crate) unsafe fn table() -> &'static [AtomicU64] {
    unsafe { View::<Header>::from_region(base(), LENGTH.load(Acquire), 0) }
        .map_or(&[], |h| h.table())
}
impl<'a> View<'a, Header> {
    // Ring geometry is immutable after publication. Validate once on attach.
    fn valid_ring(&self) -> bool {
        let off = self.ring;
        return_if!(off == 0, true);
        return_if!(off < self.first + 16, false);
        // The acquired magic publishes the ring. Check its extent before borrowing.
        let Some([r]) = (unsafe { self.slice::<AsyncRing>(off, 1) }) else {
            return false;
        };
        r.capacity.is_power_of_two()
            && r.mask == r.capacity - 1
            && r.capacity <= 512
            && AsyncRing::size(r.capacity as usize, r.max_stack_bytes as usize) <= self.size - off
    }
    pub(crate) fn table(&self) -> &'a [AtomicU64] {
        // Header::valid checks the complete table before BASE is published.
        unsafe { self.slice(size_of::<Header>(), self.count) }.unwrap_or_default()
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
    pub(crate) fn allocate(&self, bytes: usize, align: usize) -> Option<Data> {
        let guard = self.lock.acquire_with_retries(255).ok()?;
        let off = self.reserve(bytes, align)?;
        drop(guard);
        // The busy span is private until publication. Fault in its pages unlocked.
        let p = self.offset(off);
        unsafe { p.write_bytes(0, bytes) };
        Some(p)
    }
}
/// Requires quiescence, including all borrows, leases and concurrent startup.
pub unsafe fn close_session() {
    let p = BASE.swap(ptr::null_mut(), AcqRel);
    if !p.is_null() {
        drop(Mapping(p, LENGTH.load(Acquire)));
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
        crate::INVALID
    };
    let mb = cfg.shm_memory_size as usize;
    let size = if created { mb << 20 } else { 0 };
    let (mapping, dev, ino) = map(Fd(fd), size, size_of::<Header>() + 8).map_err(|_| rollback())?;
    let Mapping(p, len) = mapping;
    extern "C" {
        fn getpagesize() -> i32;
    }
    let page = unsafe { getpagesize() } as usize;
    let h = p.cast::<Header>();
    // An opener may race the creator. Read only magic before its release.
    let ok = if created {
        unsafe { create(&mapping, page, cfg) }.is_some()
    } else {
        unsafe {
            (*h).magic.load(Acquire) == MAGIC
                && View::<Header>::from_region(p, len, 0)
                    .is_some_and(|h| h.valid(len, page) && h.valid_ring())
        }
    };
    if !ok {
        drop(mapping);
        return Err(rollback());
    }
    CREATED.store(created, Release);
    DEVICE.store(dev, Release);
    INODE.store(ino, Release);
    LENGTH.store(len, Release);
    core::mem::forget(mapping); // close_session takes ownership.
    BASE.store(p, Release);
    unsafe { crate::bind_log_ring(&raw mut (*h).log) };
    Ok(())
}
// Only the exclusive creator can initialize the unpublished fields.
unsafe fn create(mapping: &Mapping, page: usize, cfg: RuntimeConfig) -> Option<()> {
    let Mapping(base, len) = *mapping;
    let p = base.cast::<Header>();
    // Openers may already read magic. Never borrow the whole header mutably.
    let h = unsafe {
        (*p).count = (cfg.max_fd_count + 1) & !1;
        (*p).first = segment::layout((*p).count);
        return_if!((*p).first + 8 > len, None);
        (*p).size = len;
        (*p).config = cfg;
        (*p).page = page;
        (*p).cpus = super::platform::bpftime_possible_cpus() as u32;
        View::<Header>::from_region(base, len, 0)?
    };
    let ready = unsafe { h.lock.init() && h.vcpus().iter().all(|v| v.init()) };
    return_if!(!ready, None);
    let at = h.words();
    at(h.first)?.store(((len - h.first) & !7) as u64, Release);
    let cfg = &h.config;
    let spec = unsafe { crate::name_bytes(cfg.async_tail_call_rules.as_ptr()) };
    let mut rules = session::rules(spec).peekable();
    if rules.peek().is_some() {
        let n = 1usize << cfg.async_tail_call_queue_size.clamp(16, 512).ilog2();
        let bytes = cfg.async_tail_call_stack_size as usize;
        let size = AsyncRing::size(n, bytes);
        let r = h.allocate(size, 8)?.cast::<AsyncRing>();
        // The private allocation covers the ring followed by n zeroed slots.
        unsafe {
            (*r).init(&h, n as u32, rules);
            let slots = core::slice::from_raw_parts(r.add(1).cast::<AsyncSlot>(), n);
            return_if!(!slots.iter().all(|s| s.lock.init()), None);
            (*p).ring = r.addr() - base.addr();
        }
    }
    unsafe { (*p).magic.store(MAGIC, Release) };
    Some(())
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
    with_ring((), |r| {
        r.flags(i as u32)
            .map_or((), |(m, ..)| unsafe { m.release() })
    })
}
/// Caller owns the corresponding vCPU lease on this thread.
pub(crate) unsafe fn release_vcpu(cpu: i32) {
    with_mapped((), |h| {
        lock::release_slot(h.vcpus(), cpu, |m| unsafe { m.release() })
    })
}
#[cfg(target_os = "linux")]
use super::{helpers::X86, raw};
#[cfg(target_os = "macos")]
unsafe extern "C" {
    safe fn kill(pid: i32, sig: i32) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn shm_open(path: *const u8, flags: i32, ...) -> i32;
    fn shm_unlink(path: *const u8) -> i32;
    safe fn ftruncate(fd: i32, len: i64) -> i32;
    #[cfg_attr(target_arch = "x86_64", link_name = "fstat$INODE64")]
    safe fn fstat(fd: i32, stat: &mut [i64; 18]) -> i32;
    pub fn munmap(addr: Data, len: usize) -> i32;
    #[link_name = "close"]
    fn libc_close(fd: i32) -> i32;
    fn mmap(addr: Data, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> Data;
}
struct Fd(i32);
impl Drop for Fd {
    fn drop(&mut self) {
        return_if!(self.0 < 0);
        close(self.0);
    }
}
#[derive(Debug, PartialEq)]
struct Mapping(Data, usize);
impl Drop for Mapping {
    fn drop(&mut self) {
        // Only successful mappings transfer ownership here.
        unsafe {
            munmap(self.0, self.1);
        }
    }
}
impl Fd {
    // The supported Linux and Darwin ABIs are all LP64.
    fn info(&self) -> Option<(usize, u64, u64)> {
        let fd = self.0;
        let mut stat = [0i64; 18];
        #[cfg(target_os = "macos")]
        let (rc, size) = (fstat(fd, &mut stat), 12);
        #[cfg(target_os = "linux")]
        let (rc, size) = {
            let args = [fd as usize, stat.as_mut_ptr() as usize, 0, 0, 0, 0];
            (unsafe { raw(if X86 { 5 } else { 80 }, args) }, 6) // fstat
        };
        return_if!(rc != 0, None);
        let len = usize::try_from(stat[size]).ok()?;
        Some((len, stat[0] as u64, stat[1] as u64))
    }
}
const MAP_FAILED: i32 = -1;
const BAD_SIZE: i32 = -2;
/// Consume fd, including on failure. A name can become visible before
/// ftruncate and mmap alone would allow SIGBUS on the first header access.
fn map(file: Fd, create: usize, min: usize) -> Result<(Mapping, u64, u64), i32> {
    let fd = file.0;
    return_if!(fd < 0, Err(-super::EBADF));
    // Only a confirmed bad size is stale. A transient OS failure is not.
    if create != 0 {
        return_if!(create < min, Err(MAP_FAILED));
        #[cfg(target_os = "linux")]
        let rc = unsafe { raw(if X86 { 77 } else { 46 }, [fd as usize, create, 0, 0, 0, 0]) };
        #[cfg(target_os = "macos")]
        let rc = ftruncate(fd, create as i64);
        return_if!(rc != 0, Err(MAP_FAILED));
    }
    let (len, dev, ino) = file.info().ok_or(MAP_FAILED)?;
    return_if!(len == 0 || len < min.max(create), Err(BAD_SIZE));
    #[cfg(target_os = "macos")]
    let p = unsafe { mmap(ptr::null_mut(), len, 3, 1, fd, 0) };
    #[cfg(target_os = "linux")]
    let p = (unsafe { raw(if X86 { 9 } else { 222 }, [0, len, 3, 1, fd as usize, 0]) }) as Data;
    let failed = p.is_null() || p.addr() >= (-4095isize) as usize;
    return_if!(failed, Err(MAP_FAILED));
    Ok((Mapping(p, len), dev, ino))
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
        assert_eq!(map(Fd(dup(fd)), 0, 1), Err(BAD_SIZE));
        assert_eq!(map(Fd(-1), 0, 1), Err(-super::EBADF));
        let (mapping, ..) = map(Fd(dup(fd)), 4096, 1)?;
        let Mapping(p, len) = mapping;
        assert!(len >= 4096);
        let view = View::<u64>::from_region(p, len, len - 24).ok_or(BAD_SIZE)?;
        assert!(view.slice::<u64>(8, 2).is_some());
        assert!(view.slice::<u64>(8, 3).is_none());
        assert!(view.slice::<u64>(9, 1).is_none());
        assert!(view.slice::<u64>(8, usize::MAX).is_none());
        assert!(view.slice::<u8>(usize::MAX, 0).is_none());
        #[cfg(target_os = "linux")]
        {
            // A writable shared mapping must fail on a read-only descriptor.
            const FCNTL: usize = if cfg!(target_arch = "x86_64") { 72 } else { 25 };
            const F_GETFD: usize = 1;
            const F_DUPFD_CLOEXEC: usize = 1030;
            let fcntl = |fd: i32, cmd, arg| super::raw(FCNTL, [fd as usize, cmd, arg, 0, 0, 0]);
            // Avoid immediate reuse of the closed fd by parallel tests.
            let high = fcntl(ro, F_DUPFD_CLOEXEC, 128) as i32;
            drop(Fd(ro));
            let file = Fd(high);
            assert_eq!(file.info().map(|m| m.0), Some(len));
            assert_eq!(map(file, 0, 1), Err(MAP_FAILED));
            assert_eq!(fcntl(high, F_GETFD, 0), -(super::EBADF as isize));
        }
        assert_eq!(map(Fd(fd), 0, len + 1), Err(BAD_SIZE));
        p.add(4095).write_volatile(1);
        assert_eq!(p.add(4095).read_volatile(), 1);
    }
    Ok(())
}
#[cfg(target_os = "linux")]
mod linux {
    use super::super::helpers::at;
    use super::{raw, Data, X86};
    use bpftime_attach_common::linux::OwnedFd;
    use core::ffi::CStr;
    fn open(path: &CStr, flags: usize, mode: usize) -> isize {
        unsafe { at(if X86 { 257 } else { 56 }, path, flags | 0o2000000, mode) }
    }
    pub fn segment(path: &CStr, create: bool, ro: bool) -> i32 {
        // O_NOFOLLOW matches shm_open. open() always supplies O_CLOEXEC.
        #[cfg(target_arch = "aarch64")]
        let nofollow = 0o100000;
        #[cfg(not(target_arch = "aarch64"))]
        let nofollow = 0o400000;
        let flags = if create { 0o302 } else { 2 * usize::from(!ro) };
        open(path, flags | nofollow, 0o600) as i32
    }
    pub fn unlink(path: &CStr) -> i32 {
        unsafe { at(if X86 { 263 } else { 35 }, path, 0, 0) as i32 }
    }
    pub unsafe fn munmap(p: Data, len: usize) {
        unsafe { raw(if X86 { 11 } else { 215 }, [p as usize, len, 0, 0, 0, 0]) };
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
        flock(name, if reader { 1 | 4 } else { 2 }).unwrap_or(-1)
    }
    pub(crate) struct FileLock(i32);
    impl Drop for FileLock {
        fn drop(&mut self) {
            unlock(self.0);
        }
    }
    pub(crate) fn try_lock(name: &[u8], reader: bool) -> Option<FileLock> {
        flock(name, if reader { 1 | 4 } else { 2 | 4 }).map(FileLock)
    }
    fn flock(name: &[u8], op: usize) -> Option<i32> {
        let path = crate::shm::session::lock_path(name.strip_prefix(b"/").unwrap_or(name));
        let fd = open(CStr::from_bytes_until_nul(&path).ok()?, 0o102, 0o666);
        unsafe {
            let file = OwnedFd::from_raw(fd as i32)?;
            raw(if X86 { 91 } else { 52 }, [fd as usize, 0o666, 0, 0, 0, 0]);
            loop {
                match raw(FLOCK, [fd as usize, op, 0, 0, 0, 0]) {
                    0 => return Some(file.into_raw()),
                    -4 if op == 2 => continue,
                    _ => return None,
                }
            }
        }
    }
    pub fn unlock(fd: i32) {
        return_if!(fd < 0);
        unsafe { raw(FLOCK, [fd as usize, 8, 0, 0, 0, 0]) };
        drop(super::Fd(fd));
    }
}
#[cfg(target_os = "linux")]
pub use linux::*;
#[cfg(target_os = "macos")]
pub fn close(fd: i32) -> i32 {
    unsafe { libc_close(fd) }
}
#[cfg(target_os = "macos")]
pub fn dead(pid: i32) -> bool {
    kill(pid, 0) < 0 && crate::host_errno() == 3
}
#[cfg(target_os = "macos")]
pub fn segment(path: &core::ffi::CStr, create: bool, ro: bool) -> i32 {
    let flags = if create { 0xa02 } else { 2 * usize::from(!ro) };
    unsafe {
        let fd = shm_open(path.as_ptr().cast(), flags as i32, 0o600u32);
        if fd < 0 {
            -*super::errno()
        } else if fcntl(fd, 2, 1i32) < 0 {
            let e = -*super::errno();
            drop(Fd(fd));
            e
        } else {
            fd
        }
    }
}
#[cfg(target_os = "macos")]
pub fn unlink(path: &core::ffi::CStr) -> i32 {
    unsafe { shm_unlink(path.as_ptr().cast()) }
}
