// SPDX-License-Identifier: MIT
//! Map a POSIX segment at setup. Only the exclusive creator sizes it.

use crate::map::Data;
use crate::shm::{lock, segment, session};
use crate::{AsyncRing, AsyncSlot, Handler, RuntimeConfig};
use core::ptr;
use core::sync::atomic::{Ordering::*, *};
use lock::ShmLock;
use segment::{Header, MAGIC};
/// Check a typed range before doing pointer arithmetic. The caller owns
/// initialization, publication and the lifetime of the resulting borrow.
#[inline(always)]
pub(crate) fn span<T>(base: Data, bytes: usize, off: usize, len: usize) -> Option<*mut T> {
    return_if!(len < size_of::<T>() || len > bytes.checked_sub(off)?, None);
    let p = base.wrapping_add(off).cast::<T>();
    (!base.is_null() && p.is_aligned()).then_some(p)
}
/// Keep the allocation pointer and remaining byte count alongside the header borrow.
pub(crate) struct View<'a, T>(&'a T, Data, usize);
impl<'a, T> View<'a, T> {
    /// Keep the published session and initialized object live for `'a`.
    #[inline(always)]
    pub(crate) unsafe fn new(base: Data) -> Option<Self> {
        let (start, len) = state_mapping()?;
        unsafe { Self::from_region(start, len, base.addr().checked_sub(start.addr())?) }
    }
    // The caller guarantees initialized, live storage for the header and any typed slices.
    #[inline(always)]
    pub(crate) unsafe fn from_region(base: Data, bytes: usize, off: usize) -> Option<Self> {
        return_if!(bytes > isize::MAX as usize, None);
        let header = span::<T>(base, bytes, off, size_of::<T>())?;
        Some(Self(unsafe { &*header }, header.cast(), bytes - off))
    }
    /// The caller guarantees that an in-bounds range contains initialized
    /// elements that may be shared for the view's lifetime.
    #[inline(always)]
    pub(crate) unsafe fn slice<U>(&self, offset: usize, len: usize) -> Option<&'a [U]> {
        return_if!(offset < size_of::<T>(), None);
        let bytes = len.checked_mul(size_of::<U>())?;
        return_if!(bytes > self.2.checked_sub(offset)?, None);
        let p = self.offset(offset).cast::<U>();
        p.is_aligned()
            .then(|| unsafe { core::slice::from_raw_parts(p, len) })
    }
    #[inline(always)]
    pub(crate) fn offset(&self, bytes: usize) -> Data {
        self.1.wrapping_add(bytes)
    }
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.2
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
    queue: Option<View<'static, AsyncRing>>,
    pub table: crate::shm::handler_manager::Slots<'static>,
    pub created: bool,
    pub arena: core::ops::Range<usize>,
}
impl core::ops::Deref for Mapped {
    type Target = Header;
    fn deref(&self) -> &Header {
        self.header
    }
}
#[inline(always)]
pub(crate) fn mapped() -> Option<&'static Mapped> {
    unsafe { BASE.load(Acquire).as_ref() }
}
pub fn created() -> bool {
    mapped().is_some_and(|m| m.created)
}
#[cfg(target_os = "linux")]
pub fn unlink_current(name: &[u8]) -> bool {
    let m = some_or_return!(mapped(), false);
    let (fd, _) = session::acquire(name, 3);
    return_if!(fd < 0, false);
    let info = Fd(fd).info();
    info.is_some_and(|(_, id)| m.region.identity == id) && session::file(name, unlink) == 0
}
#[inline(always)]
pub fn base() -> Data {
    mapped().map_or(ptr::null_mut(), |m| m.region.ptr)
}
#[inline(always)]
pub fn state_mapping() -> Option<(Data, usize)> {
    mapped().map(|m| (m.region.ptr, m.region.len))
}
pub(crate) fn table() -> crate::shm::handler_manager::Slots<'static> {
    mapped().map_or(&[], |m| m.table)
}
/// Relative payloads cannot wrap into the fixed header or slot table.
#[inline(always)]
pub(crate) fn payload<T>(off: usize, len: usize) -> Option<*mut T> {
    mapped()?.payload_in(off, len)
}
impl Mapped {
    #[inline(always)]
    pub(crate) fn payload_in<T>(&self, off: usize, len: usize) -> Option<*mut T> {
        return_if!(off < self.arena.start + 16, None);
        span(self.region.ptr, self.region.len, off, len)
    }
    #[inline(always)]
    pub(crate) fn region(&self) -> (Data, usize) {
        (self.region.ptr, self.region.len)
    }
    #[inline(always)]
    pub(crate) fn offset(&self, off: usize) -> Data {
        self.region.ptr.wrapping_add(off)
    }
    #[inline(always)]
    pub(crate) fn slot(&self, fd: i32) -> *mut Handler {
        let start = size_of::<Header>() + core::mem::size_of_val(self.table);
        let slots = self.offset(start).cast::<Handler>();
        slots.wrapping_add(fd as usize)
    }
    // Only aligned words in the arena, never the header or handler table.
    pub(crate) fn word(&self, off: usize) -> Option<&AtomicU64> {
        return_if!(off < self.arena.start, None);
        unsafe { span::<AtomicU64>(self.region.ptr, self.region.len, off, 8)?.as_ref() }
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
    return_if!(p.is_null());
    unsafe { p.drop_in_place() };
}
/// Keep session users quiescent until startup completes.
pub(crate) unsafe fn start(mode: i32, name: &[u8], cfg: RuntimeConfig) -> Result<(), i32> {
    return_if!(mode == 2, Ok(()));
    if mode == 0 {
        session::file(name, unlink);
    }
    let access = if mode == 1 { 2 } else { i32::from(mode == 3) };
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
    let region = map(Fd(fd), size, size_of::<Header>() + 8).map_err(|_| rollback())?;
    let Mapping { ptr: p, len, .. } = region;
    extern "C" {
        fn getpagesize() -> i32;
    }
    let page = unsafe { getpagesize() } as usize;
    let raw = p.cast::<Header>();
    // Openers may already read magic. Never borrow the whole header mutably.
    let h = unsafe {
        if created {
            let count = (cfg.max_fd_count + 1) & !1;
            (*raw).count = count.into();
            (*raw).first = segment::layout(count);
            (*raw).size = len;
            (*raw).config = core::cell::UnsafeCell::new(cfg);
            (*raw).page = page;
            (*raw).cpus = super::platform::bpftime_possible_cpus() as u32;
        } else if (*raw).magic.load(Acquire) != MAGIC {
            return Err(rollback());
        }
        &*raw
    };
    // Use the same count for validation, table bounds and the arena boundary.
    let (count, first, size) = (h.count.load(Acquire), h.first, h.size);
    return_if!(size != len || h.page != page, Err(rollback()));
    return_if!(h.cpus > 1024, Err(rollback()));
    return_if!(count > 1048576 || count & 1 != 0, Err(rollback()));
    let valid = first == segment::layout(count) && first <= len - 8;
    return_if!(!valid, Err(rollback()));
    let table = unsafe { core::slice::from_raw_parts(raw.add(1).cast(), count) };
    let mut m = Mapped {
        region,
        queue: None,
        header: h,
        arena: first..len,
        table,
        created,
    };
    let off = if created {
        unsafe { create(&m) }.ok_or_else(rollback)?
    } else {
        h.ring.load(Acquire)
    };
    if off != 0 {
        return_if!(off < first + 16, Err(rollback()));
        let r = unsafe { View::<AsyncRing>::from_region(p, len, off) }.ok_or_else(rollback)?;
        let n = r.capacity;
        let valid = n.is_power_of_two()
            && n <= 512
            && r.mask == n - 1
            && AsyncRing::size(n as usize, r.max_stack_bytes as usize) <= r.2;
        return_if!(!valid, Err(rollback()));
        m.queue = Some(r);
    }
    if created {
        h.ring.store(off, Relaxed);
        h.magic.store(MAGIC, Release);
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
    h.word(h.arena.start)?
        .store((h.arena.len() & !7) as u64, Release);
    let cfg = h.config();
    let spec = unsafe { crate::name_bytes(cfg.async_tail_call_rules.as_ptr()) };
    let mut rules = session::rules(spec).peekable();
    return_if!(rules.peek().is_none(), Some(0));
    let n = 1usize << cfg.async_tail_call_queue_size.clamp(16, 512).ilog2();
    let bytes = cfg.async_tail_call_stack_size as usize;
    let size = AsyncRing::size(n, bytes);
    let r = h.allocate(size, 8)?.cast::<AsyncRing>();
    // The private allocation covers the ring followed by n zeroed slots.
    unsafe {
        (*r).init(h, n as u32, rules);
        let slots = core::slice::from_raw_parts(r.add(1).cast::<AsyncSlot>(), n);
        return_if!(!slots.iter().all(|s| s.lock.init()), None);
        Some(r.addr() - h.region.ptr.addr())
    }
}
pub(crate) fn ring() -> Option<&'static View<'static, AsyncRing>> {
    // Both creation and attach establish the full slot and stack extents.
    mapped()?.queue.as_ref()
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
    if let Some((lock, ..)) = ring().and_then(|r| r.flags(i as u32)) {
        unsafe { lock.release() }
    }
}
/// Caller owns the corresponding vCPU lease on this thread.
pub(crate) unsafe fn release_vcpu(cpu: i32) {
    if let Some(h) = mapped() {
        lock::release_slot(h.vcpus(), cpu, |m| unsafe { m.release() })
    }
}
#[cfg(target_os = "linux")]
use bpftime_attach_common::linux;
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
    pub safe fn close(fd: i32) -> i32;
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
struct Mapping {
    ptr: Data,
    len: usize,
    identity: (u64, u64),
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
    fn info(&self) -> Option<(usize, (u64, u64))> {
        let fd = self.0;
        let mut stat = [0i64; 18];
        #[cfg(target_os = "macos")]
        let (rc, size) = (fstat(fd, &mut stat), 12);
        #[cfg(target_os = "linux")]
        let (rc, size) = (
            unsafe { linux!(5, 80, fd, stat.as_mut_ptr(), 0, 0, 0, 0) },
            6,
        );
        return_if!(rc != 0, None);
        let len = usize::try_from(stat[size]).ok()?;
        Some((len, (stat[0] as u64, stat[1] as u64)))
    }
}
const MAP_FAILED: i32 = -1;
const BAD_SIZE: i32 = -2;
/// Consume fd, including on failure. A name can become visible before
/// ftruncate and mmap alone would allow SIGBUS on the first header access.
fn map(file: Fd, create: usize, min: usize) -> Result<Mapping, i32> {
    let fd = file.0;
    return_if!(fd < 0, Err(-super::EBADF));
    // Only a confirmed bad size is stale. A transient OS failure is not.
    if create != 0 {
        return_if!(create < min, Err(MAP_FAILED));
        #[cfg(target_os = "linux")]
        let rc = unsafe { linux!(77, 46, fd, create, 0, 0, 0, 0) };
        #[cfg(target_os = "macos")]
        let rc = ftruncate(fd, create as i64);
        return_if!(rc != 0, Err(MAP_FAILED));
    }
    let (len, identity) = file.info().ok_or(MAP_FAILED)?;
    return_if!(len == 0 || len < min.max(create), Err(BAD_SIZE));
    #[cfg(target_os = "macos")]
    let ptr = unsafe { mmap(ptr::null_mut(), len, 3, 1, fd, 0) };
    #[cfg(target_os = "linux")]
    let ptr = (unsafe { linux!(9, 222, 0, len, 3, 1, fd, 0) }) as Data;
    let failed = ptr.is_null() || ptr.addr() >= (-4095isize) as usize;
    return_if!(failed, Err(MAP_FAILED));
    Ok(Mapping { ptr, len, identity })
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
        let mapping = map(Fd(dup(fd)), 4096, 1)?;
        let Mapping { ptr: p, len, .. } = mapping;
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
mod posix {
    use super::{linux, Data, Fd};
    use crate::sys::os::{at, X86};
    use core::ffi::CStr;
    fn open(path: &CStr, flags: usize, mode: usize) -> isize {
        unsafe { at(if X86 { 257 } else { 56 }, path, flags | 0o2000000, mode) }
    }
    pub fn segment(path: &CStr, create: bool, ro: bool) -> i32 {
        // O_NOFOLLOW matches shm_open. open() always supplies O_CLOEXEC.
        let arm = cfg!(target_arch = "aarch64");
        let nofollow = if arm { 0o100000 } else { 0o400000 };
        let flags = if create { 0o302 } else { 2 * usize::from(!ro) };
        open(path, flags | nofollow, 0o600) as i32
    }
    pub fn unlink(path: &CStr) -> i32 {
        unsafe { at(if X86 { 263 } else { 35 }, path, 0, 0) as i32 }
    }
    pub unsafe fn munmap(p: Data, len: usize) {
        unsafe { linux!(11, 215, p, len, 0, 0, 0, 0) };
    }
    pub fn close(fd: i32) -> i32 {
        unsafe { linux!(3, 57, fd, 0, 0, 0, 0, 0) as i32 }
    }
    // EPERM still denotes a live PID. Only ESRCH permits reclamation.
    pub fn dead(pid: i32) -> bool {
        unsafe { linux!(62, 129, pid, 0, 0, 0, 0, 0) == -3 }
    }
    pub struct FileLock(Fd);
    impl Drop for FileLock {
        fn drop(&mut self) {
            let Fd(fd) = self.0;
            unsafe { linux!(73, 32, fd, 8, 0, 0, 0, 0) };
        }
    }
    pub fn lock(name: &[u8], reader: bool) -> Option<FileLock> {
        flock(name, if reader { 1 | 4 } else { 2 })
    }
    pub(crate) fn try_unlink_lock(name: &[u8]) -> Option<FileLock> {
        flock(name, 2 | 4)
    }
    fn flock(name: &[u8], op: usize) -> Option<FileLock> {
        let path = crate::shm::session::lock_path(name.strip_prefix(b"/").unwrap_or(name));
        let fd = open(CStr::from_bytes_until_nul(&path).ok()?, 0o102, 0o666) as i32;
        return_if!(fd < 0, None);
        let file = Fd(fd);
        unsafe {
            linux!(91, 52, fd, 0o666, 0, 0, 0, 0);
            loop {
                match linux!(73, 32, fd, op, 0, 0, 0, 0) {
                    0 => return Some(FileLock(file)),
                    -4 if op == 2 => continue,
                    _ => return None,
                }
            }
        }
    }
}
#[cfg(target_os = "linux")]
pub use posix::*;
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
