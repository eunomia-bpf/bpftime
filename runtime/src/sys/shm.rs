// SPDX-License-Identifier: MIT
//! Map a POSIX segment at setup. Only the exclusive creator sizes it.

use super::abi::*;
use crate::map::Data;
use crate::shm::{lock::ShmLock, segment, session};
use crate::{AsyncFrame, AsyncRing, AsyncSlot, Handler, RuntimeConfig};
use core::sync::atomic::{Ordering::*, *};
use core::{ffi::CStr, num::NonZeroUsize, ptr, slice::from_raw_parts_mut as slice_mut};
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
    // The caller guarantees initialized, live storage for the header and any typed slices.
    #[inline(always)]
    pub(crate) unsafe fn from_region(base: Data, bytes: usize, off: usize) -> Option<Self> {
        return_if!(bytes > isize::MAX as usize, None);
        let h = span::<T>(base, bytes, off, size_of::<T>())?;
        Some(Self(unsafe { &*h }, h.cast(), bytes - off))
    }
    /// The caller guarantees that an in-bounds range contains initialized
    /// elements that may be shared for the view's lifetime.
    #[inline(always)]
    pub(crate) unsafe fn slice<U>(&self, offset: usize, len: usize) -> Option<&'a [U]> {
        return_if!(offset < size_of::<T>(), None);
        let bytes = len.checked_mul(size_of::<U>())?;
        // An empty trailing array still requires U alignment but occupies no bytes.
        let p = span::<[U; 0]>(self.1, self.2, offset, bytes)?.cast::<U>();
        Some(unsafe { core::slice::from_raw_parts(p, len) })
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
struct Live(core::cell::UnsafeCell<core::mem::MaybeUninit<Mapped>>);
unsafe impl Sync for Live {}
static LIVE: Live = Live(core::cell::UnsafeCell::new(core::mem::MaybeUninit::uninit()));
static BASE: AtomicPtr<Mapped> = AtomicPtr::new(ptr::null_mut());
pub(crate) struct Mapped {
    region: Mapping,
    header: &'static Header,
    handlers: *mut Handler,
    pub queue: Option<View<'static, AsyncRing>>,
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
pub fn unlink_current(m: &Mapped, name: &[u8]) -> bool {
    let mut buf = [0; 265];
    let path = some_or_return!(session::path(&mut buf, name).ok(), false);
    let fd = Fd(segment(path, false, true));
    fd.0 >= 0 && fd.info().is_some_and(|(_, id)| m.region.identity == id) && unlink(path) == 0
}
#[inline(always)]
pub fn state_mapping() -> Option<(Data, usize)> {
    mapped().map(|m| (m.region.ptr, m.region.len))
}
pub(crate) fn table() -> crate::shm::handler_manager::Slots<'static> {
    mapped().map_or(&[], |m| m.table)
}
impl Mapped {
    /// Relative payloads cannot wrap into the fixed header or slot table.
    #[inline(always)]
    pub(crate) fn payload<T>(&self, off: usize, len: usize) -> Option<*mut T> {
        return_if!(off < self.arena.start + 16, None);
        span(self.region.ptr, self.region.len, off, len)
    }
    #[inline(always)]
    pub(crate) fn offset(&self, off: usize) -> Data {
        self.region.ptr.wrapping_add(off)
    }
    #[inline(always)]
    pub(crate) fn slot(&self, fd: i32) -> *mut Handler {
        self.handlers.wrapping_add(fd as usize)
    }
    // Only aligned words in the arena, never the header or handler table.
    pub(crate) fn word(&self, off: usize) -> Option<&AtomicU64> {
        return_if!(off < self.arena.start, None);
        unsafe { span::<AtomicU64>(self.region.ptr, self.region.len, off, 8)?.as_ref() }
    }
}
/// Requires quiescence, including all borrows, leases and concurrent startup.
pub unsafe fn close_session() {
    let p = BASE.swap(ptr::null_mut(), AcqRel);
    return_if!(p.is_null());
    unsafe { p.drop_in_place() };
}
fn attach_segment(fd: i32, created: bool, cfg: RuntimeConfig) -> Option<Mapped> {
    let size = if created {
        (cfg.shm_memory_size as usize) << 20
    } else {
        0
    };
    let region = map(Fd(fd), size, size_of::<Header>() + 8).ok()?;
    let (p, len, page) = (region.ptr, region.len, super::os::getpagesize() as usize);
    let raw = p.cast::<Header>();
    // Openers may already read magic. Never borrow the whole header mutably.
    let h = unsafe {
        if created {
            let c = (cfg.max_fd_count + 1) & !1;
            ((*raw).count, (*raw).first, (*raw).size) = (c.into(), segment::layout(c), len);
            (*raw).config = core::cell::UnsafeCell::new(cfg);
            let cpus = super::platform::bpftime_possible_cpus() as u32;
            ((*raw).page, (*raw).cpus) = (page, cpus);
        } else if (*raw).magic.load(Acquire) != MAGIC {
            return None;
        }
        &*raw
    };
    // Use the same count for validation, table bounds and the arena boundary.
    let (count, first) = (h.count.load(Acquire), h.first);
    let bad = h.size != len || h.page != page || h.cpus > 1024 || count > 1048576 || count & 1 != 0;
    return_if!(
        bad || first != segment::layout(count) || first > len - 8,
        None
    );
    let table = unsafe { core::slice::from_raw_parts(raw.add(1).cast(), count) };
    let handlers = p.wrapping_add(first).cast::<Handler>().wrapping_sub(count);
    let mut m = Mapped {
        region,
        queue: None,
        header: h,
        handlers,
        arena: first..len,
        table,
        created,
    };
    return_if!(created && create(&m).is_none(), None);
    let off = h.ring.load(Acquire);
    if off != 0 {
        return_if!(off < first + 16, None);
        let r = unsafe { View::<AsyncRing>::from_region(p, len, off) }?;
        let n = r.capacity;
        let need = AsyncRing::size(n as usize, r.max_stack_bytes as usize);
        return_if!(
            !n.is_power_of_two() || n > 512 || r.mask != n - 1 || need > r.2,
            None
        );
        m.queue = Some(r);
    }
    if created {
        h.magic.store(MAGIC, Release);
    }
    Some(m)
}
fn open_segment(mode: i32, name: &[u8], cfg: RuntimeConfig) -> Result<Mapped, i32> {
    let mut buf = [0; 265];
    let path = session::path(&mut buf, name)?;
    if mode == 0 {
        unlink(path);
    }
    // Only the exclusive creator sizes or rolls back a mapping.
    let exclusive = mode != 1;
    let (fd, created) = match segment(path, exclusive, false) {
        rc if mode == 3 && rc == -super::EEXIST as i32 => (segment(path, false, false), false),
        fd => (fd, exclusive),
    };
    return_if!(fd < 0, Err(fd));
    // The mapping owns the memory. Only the exclusive creator owns the name.
    attach_segment(fd, created, cfg).ok_or_else(|| {
        if created {
            unlink(path);
        }
        crate::INVALID
    })
}
/// Keep session users quiescent until startup completes.
pub(crate) unsafe fn start(mode: i32, name: &[u8], cfg: RuntimeConfig) -> Result<(), i32> {
    return_if!(mode == 2, Ok(()));
    let m = open_segment(mode, name, cfg)?;
    let (local, log) = (
        LIVE.0.get().cast::<Mapped>(),
        (&raw const m.header.log).cast_mut(),
    );
    unsafe { local.write(m) };
    BASE.store(local, Release);
    crate::bind_log_ring(log);
    Ok(())
}
fn create(h: &Mapped) -> Option<()> {
    return_if!(
        !unsafe { h.lock.init() && h.vcpus().iter().all(|v| v.init()) },
        None
    );
    h.word(h.arena.start)?
        .store((h.arena.len() & !7) as u64, Release);
    let cfg = h.config();
    let spec = unsafe { crate::name_bytes(cfg.async_tail_call_rules.as_ptr()) };
    let mut rules = session::rules(spec).peekable();
    return_if!(rules.peek().is_none(), Some(()));
    let n = 1usize << cfg.async_tail_call_queue_size.clamp(16, 512).ilog2();
    let off = h.allocate(
        AsyncRing::size(n, cfg.async_tail_call_stack_size as usize),
        8,
    )?;
    let r = h.offset(off).cast::<AsyncRing>();
    // The private allocation covers the ring followed by n zeroed slots.
    unsafe { (*r).init(h, n as u32, rules) };
    let slots = unsafe { core::slice::from_raw_parts(r.add(1).cast::<AsyncSlot>(), n) };
    return_if!(!slots.iter().all(|s| unsafe { s.lock.init() }), None);
    h.ring.store(off, Relaxed);
    Some(())
}
pub(crate) fn ring() -> Option<&'static View<'static, AsyncRing>> {
    // Both creation and attach establish the full slot and stack extents.
    mapped()?.queue.as_ref()
}
impl View<'_, AsyncRing> {
    pub(crate) fn slot(&self, i: u32) -> Option<*mut AsyncSlot> {
        (i < self.capacity).then(|| self.offset(AsyncRing::size(i as usize, 0)).cast())
    }
    pub(crate) fn flags(&self, i: u32) -> Option<(&ShmLock, &AtomicU8, &AtomicU8)> {
        let p = self.slot(i)?;
        // Never form a shared reference over a producer's mutable payload.
        unsafe { Some((&(*p).lock, &(*p).frame.ready, &(*p).frame.executing)) }
    }
    /// Borrow the thread's leased slot payload while `ready == 0`, then publish it.
    /// Restores the TLS lease slot unconditionally after callback execution.
    pub(crate) fn publish_leased(
        &self,
        tls: &super::platform::Tls,
        fill: impl FnOnce(&mut AsyncFrame, &mut [u8]) -> bool,
    ) -> bool {
        let saved = tls.slot.replace(-1);
        let slot = u32::try_from(saved).ok();
        let hit = slot.and_then(|idx| self.slot(idx).zip(self.flags(idx)));
        if let Some((ptr, (_, ready, exec))) = hit.filter(|(_, (_, rd, _))| rd.load(Acquire) == 0) {
            let max = self.max_stack_bytes as usize;
            let off = AsyncRing::size(self.capacity as usize, 0) + saved as usize * max;
            // SAFETY: `tls.slot` proves exclusive lease ownership; `ready == 0` excludes readers.
            let stack = NonZeroUsize::new(max).map_or(&mut [][..], |len| unsafe {
                slice_mut(self.offset(off), len.get())
            });
            let ok = fill(unsafe { &mut (*ptr).frame }, stack);
            exec.store(0, Relaxed);
            ready.swap(1, AcqRel);
            // Still holding the lease. Either reset cleared ready or our swap
            // acquired its invalidation and we must discard this old target.
            (!ok).then(|| ready.store(0, Release));
            self.enqueued.fetch_add(1, Relaxed);
            tls.slot.set(saved);
            return true;
        }
        tls.slot.set(saved);
        self.sync_fallbacks.fetch_add(1, Relaxed);
        false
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
    if let Some(lock) = mapped().and_then(|h| h.vcpus().get(cpu as usize)) {
        unsafe { lock.release() }
    }
}
#[cfg(target_os = "linux")]
pub use super::linux::{close, munmap, unlink};
#[cfg(target_os = "macos")]
unsafe extern "C" {
    safe fn kill(pid: i32, sig: i32) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn shm_open(path: *const u8, flags: i32, ...) -> i32;
    fn shm_unlink(path: *const u8) -> i32;
    safe fn ftruncate(fd: i32, len: i64) -> i32;
    pub fn munmap(addr: Data, len: usize) -> i32;
    pub safe fn close(fd: i32) -> i32;
    pub(crate) fn mmap(addr: Data, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> Data;
}
struct Fd(i32);
impl Drop for Fd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            close(self.0);
        }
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
        unsafe { munmap(self.ptr, self.len) };
    }
}
impl Fd {
    fn info(&self) -> Option<(usize, (u64, u64))> {
        let st = super::os::stat(self.0, c"", 0).ok()?;
        Some((usize::try_from(st[5] as i64).ok()?, (st[0], st[1])))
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
        let rc = super::linux::ftruncate(fd, create);
        #[cfg(target_os = "macos")]
        let rc = ftruncate(fd, create as i64);
        return_if!(rc != 0, Err(MAP_FAILED));
    }
    let (len, identity) = file.info().ok_or(MAP_FAILED)?;
    return_if!(len == 0 || len < min.max(create), Err(BAD_SIZE));
    let prot = PROT_READ | PROT_WRITE;
    #[cfg(target_os = "macos")]
    let ptr = unsafe { mmap(ptr::null_mut(), len, prot, MAP_SHARED, fd, 0) };
    #[cfg(target_os = "linux")]
    let ptr = unsafe { crate::sys!(SYS_MMAP, 0, len, prot, MAP_SHARED, fd, 0) } as Data;
    return_if!(
        ptr.is_null() || ptr.addr() >= (-4095isize) as usize,
        Err(MAP_FAILED)
    );
    Ok(Mapping { ptr, len, identity })
}
#[test]
fn reject_unsized_shm_before_mapping() -> Result<(), i32> {
    extern "C" {
        fn dup(fd: i32) -> i32;
    }
    extern crate std;
    let id = std::format!("/bpftime-{}", std::process::id());
    let name = std::ffi::CString::new(id).map_err(|_| crate::INVALID)?;
    let mut buf = [0; 265];
    let path = session::path(&mut buf, name.to_bytes())?;
    unsafe {
        let fd = segment(path, true, false);
        assert!(fd >= 0);
        #[cfg(target_os = "linux")]
        let ro = segment(path, false, true);
        assert!(crate::remove_shm(name.to_bytes()));
        assert_eq!(map(Fd(dup(fd)), 0, 1), Err(BAD_SIZE));
        assert_eq!(map(Fd(-1), 0, 1), Err(-super::EBADF));
        let mapping = map(Fd(dup(fd)), 4096, 1)?;
        let Mapping { ptr: p, len, .. } = mapping;
        assert!(len >= 4096);
        let view = View::<u64>::from_region(p, len, len - 24).ok_or(BAD_SIZE)?;
        assert!(view.slice::<u64>(8, 2).is_some());
        for (off, count) in [(8, 3), (9, 1), (8, usize::MAX)] {
            assert!(view.slice::<u64>(off, count).is_none());
        }
        assert!(view.slice::<u8>(usize::MAX, 0).is_none());
        #[cfg(target_os = "linux")]
        {
            // A writable shared mapping must fail on a read-only descriptor.
            // Avoid immediate reuse of the closed fd by parallel tests.
            let high = crate::sys!(SYS_FCNTL, ro, F_DUPFD_CLOEXEC, 128) as i32;
            drop(Fd(ro));
            let file = Fd(high);
            assert_eq!(file.info().map(|m| m.0), Some(len));
            assert_eq!(map(file, 0, 1), Err(MAP_FAILED));
            let flags = crate::sys!(SYS_FCNTL, high, F_GETFD);
            assert_eq!(flags, -(super::EBADF as isize));
        }
        assert_eq!(map(Fd(fd), 0, len + 1), Err(BAD_SIZE));
        p.add(4095).write_volatile(1);
        assert_eq!(p.add(4095).read_volatile(), 1);
    }
    Ok(())
}
fn open_flags(create: bool, ro: bool) -> i32 {
    [
        if ro { O_RDONLY } else { O_RDWR },
        O_CREAT | O_EXCL | O_RDWR,
    ][usize::from(create)]
}
// Decision: runtime only opens/closes /dev/shm/<name>; no /tmp lock files.
#[cfg(target_os = "linux")]
pub fn segment(path: &CStr, create: bool, ro: bool) -> i32 {
    let flags = open_flags(create, ro) | O_CLOEXEC | O_NOFOLLOW;
    unsafe { crate::sys!(SYS_OPENAT, AT_FDCWD, path.as_ptr(), flags, 0o600) as i32 }
}
// EPERM still denotes a live PID. Only ESRCH permits reclamation.
#[cfg(target_os = "linux")]
pub fn dead(pid: i32) -> bool {
    super::linux::kill(pid, 0) == -(ESRCH as isize)
}
#[cfg(target_os = "macos")]
pub fn dead(pid: i32) -> bool {
    kill(pid, 0) < 0 && crate::host_errno() == ESRCH
}
#[cfg(target_os = "macos")]
pub fn segment(path: &CStr, create: bool, ro: bool) -> i32 {
    let fd = unsafe { shm_open(path.as_ptr().cast(), open_flags(create, ro), 0o600u32) };
    return_if!(fd < 0, -crate::host_errno());
    return_if!(unsafe { fcntl(fd, F_SETFD, FD_CLOEXEC) } >= 0, fd);
    let e = -crate::host_errno();
    drop(Fd(fd));
    e
}
#[cfg(target_os = "macos")]
pub fn unlink(path: &CStr) -> i32 {
    unsafe { shm_unlink(path.as_ptr().cast()) }
}
