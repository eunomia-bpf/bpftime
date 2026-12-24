// SPDX-License-Identifier: MIT
//! Map a POSIX segment at setup. Only the exclusive creator sizes it.

use crate::map::Data;
use crate::shm::{lock, segment, session};
use crate::{AsyncRing, AsyncSlot, RuntimeConfig};
use core::ptr;
use core::sync::atomic::{Ordering::*, *};
use lock::ShmLock;
use segment::{Header, MAGIC};
pub(crate) fn span<T>(base: Data, bytes: usize, off: usize, len: usize) -> Option<*mut T> {
    return_if!(len < size_of::<T>() || len > bytes.checked_sub(off)?, None);
    let p = base.wrapping_add(off).cast::<T>();
    (!base.is_null() && p.is_aligned()).then_some(p)
}
/// Keep the allocation pointer and remaining byte count alongside the header borrow.
pub(crate) struct View<'a, T>(&'a T, Data, usize);
impl<'a, T> View<'a, T> {
    /// Keep the published session and initialized object live for `'a`.
    pub(crate) unsafe fn new(base: Data) -> Option<Self> {
        let (start, len) = state_mapping()?;
        unsafe { Self::from_region(start, len, base.addr().checked_sub(start.addr())?) }
    }
    // The caller guarantees initialized, live storage for the header and any typed slices.
    pub(super) unsafe fn from_region(base: Data, bytes: usize, off: usize) -> Option<Self> {
        return_if!(bytes > isize::MAX as usize, None);
        let header = span::<T>(base, bytes, off, size_of::<T>())?;
        Some(Self(unsafe { &*header }, header.cast(), bytes - off))
    }
    pub(crate) unsafe fn slice<U>(&self, offset: usize, len: usize) -> Option<&'a [U]> {
        let bytes = len.checked_mul(size_of::<U>())?;
        return_if!(
            offset < size_of::<T>() || bytes > self.2.checked_sub(offset)?,
            None
        );
        let p = self.offset(offset).cast::<U>();
        p.is_aligned()
            .then(|| unsafe { core::slice::from_raw_parts(p, len) })
    }
    pub(crate) fn offset(&self, bytes: usize) -> Data {
        self.1.wrapping_add(bytes)
    }
}
impl<T> core::ops::Deref for View<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.0
    }
}
// One process-local owner. BASE publishes all validated views together.
// Only unsafe, quiescent teardown may end these session-long borrows.
static mut LIVE: core::mem::MaybeUninit<Mapped> = core::mem::MaybeUninit::uninit();
static BASE: AtomicPtr<Mapped> = AtomicPtr::new(ptr::null_mut());
pub(crate) struct Mapped {
    region: Mapping,
    header: &'static Header,
    pub table: &'static [AtomicU64],
    pub created: bool,
    #[cfg(target_os = "linux")]
    identity: (u64, u64),
}
impl core::ops::Deref for Mapped {
    type Target = Header;
    fn deref(&self) -> &Header {
        self.header
    }
}
pub(crate) fn mapped() -> Option<&'static Mapped> {
    unsafe { BASE.load(Acquire).as_ref() }
}
pub fn created() -> bool {
    mapped().is_some_and(|m| m.created)
}
#[cfg(target_os = "linux")]
pub fn unlink_current(name: &[u8]) -> bool {
    let (fd, _) = session::acquire(name, 3);
    return_if!(fd < 0, false);
    Fd(fd)
        .info()
        .is_some_and(|(_, dev, ino)| mapped().is_some_and(|m| m.identity == (dev, ino)))
        && session::file(name, unlink) == 0
}
pub fn base() -> Data {
    mapped().map_or(ptr::null_mut(), |m| m.region.ptr)
}
pub fn state_mapping() -> Option<(Data, usize)> {
    mapped().map(|m| (m.region.ptr, m.region.len))
}
pub(crate) fn table() -> &'static [AtomicU64] {
    mapped().map_or(&[], |m| m.table)
}
pub(crate) fn payload<T>(off: usize, len: usize) -> Option<*mut T> {
    let m = mapped()?;
    return_if!(off < m.first + 16, None);
    span(m.region.ptr, m.region.len, off, len)
}
impl Mapped {
    pub(crate) fn offset(&self, off: usize) -> Data {
        self.region.ptr.wrapping_add(off)
    }
    pub(crate) fn slot(&self, fd: i32) -> *mut crate::Handler {
        let start = size_of::<Header>() + core::mem::size_of_val(self.table);
        self.offset(start)
            .cast::<crate::Handler>()
            .wrapping_add(fd as usize)
    }
    fn valid_ring(&self) -> bool {
        let off = self.ring.load(Relaxed);
        return_if!(off == 0, true);
        return_if!(off < self.first + 16, false);
        let Some(r) = (unsafe { View::<AsyncRing>::from_region(self.region.ptr, self.size, off) })
        else {
            return false;
        };
        r.capacity.is_power_of_two()
            && r.mask == r.capacity - 1
            && r.capacity <= 512
            && AsyncRing::size(r.capacity as usize, r.max_stack_bytes as usize) <= self.size - off
    }
    // Only aligned words in the arena, never the header or handler table.
    pub(crate) fn word(&self, off: usize) -> Option<&AtomicU64> {
        return_if!(
            off < self.first || off > self.size - 8 || off & 7 != 0,
            None
        );
        Some(unsafe { &*self.offset(off).cast() })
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
        unsafe { p.drop_in_place() };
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
    let (region, _dev, _ino) =
        map(Fd(fd), size, size_of::<Header>() + 8).map_err(|_| rollback())?;
    let Mapping { ptr: p, len } = region;
    extern "C" {
        fn getpagesize() -> i32;
    }
    let page = unsafe { getpagesize() } as usize;
    let raw = p.cast::<Header>();
    // Openers may already read magic. Never borrow the whole header mutably.
    let h = unsafe {
        if created {
            (*raw).count = (cfg.max_fd_count + 1) & !1;
            (*raw).first = segment::layout((*raw).count);
            (*raw).size = len;
            (*raw).config = core::cell::UnsafeCell::new(cfg);
            (*raw).page = page;
            (*raw).cpus = super::platform::bpftime_possible_cpus() as u32;
        } else if (*raw).magic.load(Acquire) != MAGIC {
            return Err(rollback());
        }
        &*raw
    };
    return_if!(!h.valid(len, page), Err(rollback()));
    // valid checks count, alignment and the complete trailing table.
    let table = unsafe { core::slice::from_raw_parts(raw.add(1).cast(), h.count) };
    let m = Mapped {
        region,
        header: h,
        table,
        created,
        #[cfg(target_os = "linux")]
        identity: (_dev, _ino),
    };
    if created {
        let ring = unsafe { create(&m) }.ok_or_else(rollback)?;
        h.ring.store(ring, Relaxed);
        h.magic.store(MAGIC, Release);
    } else if !m.valid_ring() {
        return Err(rollback());
    }
    let local = (&raw mut LIVE).cast::<Mapped>();
    unsafe { local.write(m) };
    BASE.store(local, Release);
    crate::bind_log_ring((&raw const h.log).cast_mut());
    Ok(())
}
unsafe fn create(h: &Mapped) -> Option<usize> {
    let ready = unsafe { h.lock.init() && h.vcpus().iter().all(|v| v.init()) };
    return_if!(!ready, None);
    h.word(h.first)?
        .store(((h.size - h.first) & !7) as u64, Release);
    let cfg = h.config();
    let spec = unsafe { crate::name_bytes(cfg.async_tail_call_rules.as_ptr()) };
    let mut rules = session::rules(spec).peekable();
    if rules.peek().is_some() {
        let n = 1usize << cfg.async_tail_call_queue_size.clamp(16, 512).ilog2();
        let bytes = cfg.async_tail_call_stack_size as usize;
        let size = AsyncRing::size(n, bytes);
        let r = h.allocate(size, 8)?.cast::<AsyncRing>();
        // The private allocation covers the ring followed by n zeroed slots.
        unsafe {
            (*r).init(h, n as u32, rules);
            let slots = core::slice::from_raw_parts(r.add(1).cast::<AsyncSlot>(), n);
            return_if!(!slots.iter().all(|s| s.lock.init()), None);
            return Some(r.addr() - h.region.ptr.addr());
        }
    }
    Some(0)
}
pub(crate) fn ring() -> Option<View<'static, AsyncRing>> {
    // Both creation and attach establish the full slot and stack extents.
    let m = mapped()?;
    let off = m.ring.load(Relaxed);
    return_if!(off == 0, None);
    unsafe { View::from_region(m.region.ptr, m.size, off) }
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
    if let Some(r) = ring() {
        r.flags(i as u32)
            .map_or((), |(m, ..)| unsafe { m.release() })
    }
}
/// Caller owns the corresponding vCPU lease on this thread.
pub(crate) unsafe fn release_vcpu(cpu: i32) {
    if let Some(h) = mapped() {
        lock::release_slot(h.vcpus(), cpu, |m| unsafe { m.release() })
    }
}
#[cfg(target_os = "linux")]
use super::{os::X86, raw};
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
    pub fn close(fd: i32) -> i32;
    fn mmap(addr: Data, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> Data;
}
struct Fd(i32);
impl Drop for Fd {
    fn drop(&mut self) {
        return_if!(self.0 < 0);
        #[cfg(target_os = "macos")]
        unsafe {
            close(self.0);
        }
        #[cfg(target_os = "linux")]
        close(self.0);
    }
}
#[derive(Debug, PartialEq)]
struct Mapping {
    ptr: Data,
    len: usize,
}
impl Drop for Mapping {
    fn drop(&mut self) {
        // Only successful mappings transfer ownership here.
        unsafe {
            munmap(self.ptr, self.len);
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
    Ok((Mapping { ptr: p, len }, dev, ino))
}
#[test]
fn reject_unsized_shm_before_mapping() -> Result<(), i32> {
    extern "C" {
        fn dup(fd: i32) -> i32;
    }
    let mut buf = *b"/bpftime-00000000\0";
    let pid = crate::sys::os::local_pid();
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
        let Mapping { ptr: p, len } = mapping;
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
    use super::super::os::at;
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
