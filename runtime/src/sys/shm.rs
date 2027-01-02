// SPDX-License-Identifier: MIT
//! Map a POSIX segment at setup. Only the exclusive creator sizes it.

use super::{abi::*, lock::Bss, ShmSlice};
use core::cell::UnsafeCell;
use core::sync::atomic::{Ordering::*, *};
use core::{ffi::CStr, mem::MaybeUninit, ops::Range, ptr, ptr::NonNull, slice::from_raw_parts};

/// # Safety
/// Implementors must be `Sync` and allow arbitrary initialized bit patterns in shared memory.
pub(crate) unsafe trait ShmPod: Sized + Sync {}
unsafe impl ShmPod for AtomicU8 {}
unsafe impl ShmPod for AtomicI32 {}
unsafe impl ShmPod for AtomicU32 {}
unsafe impl ShmPod for AtomicU64 {}
unsafe impl ShmPod for super::lock::RawLock {}
#[cfg(test)]
unsafe impl ShmPod for u64 {}

/// Check a typed range before doing pointer arithmetic. The caller owns
/// initialization, publication and the lifetime of the resulting borrow.
#[inline(always)]
pub(crate) fn span<T>(base: NonNull<u8>, cap: usize, off: usize, len: usize) -> Option<NonNull<T>> {
    return_if!(len < size_of::<T>() || len > cap.checked_sub(off)?, None);
    let raw = base.as_ptr().wrapping_add(off).cast::<T>();
    raw.is_aligned().then(|| NonNull::new(raw)).flatten()
}
/// Keep the allocation pointer and remaining byte count alongside the header borrow.
pub(crate) struct View<'a, T>(&'a T, NonNull<u8>, usize);
impl<'a, T> View<'a, T> {
    // The caller guarantees initialized, live storage for the header and any typed slices.
    #[inline(always)]
    pub(crate) unsafe fn from_region(base: NonNull<u8>, bytes: usize, off: usize) -> Option<Self> {
        return_if!(bytes > isize::MAX as usize, None);
        let hdr = span::<T>(base, bytes, off, size_of::<T>())?;
        Some(Self(unsafe { hdr.as_ref() }, hdr.cast(), bytes - off))
    }
    /// The caller guarantees that an in-bounds range contains initialized
    /// elements that may be shared for the view's lifetime.
    #[inline(always)]
    pub(crate) unsafe fn slice_raw<U>(&self, off: usize, len: usize) -> Option<&'a [U]> {
        let bytes = (off >= size_of::<T>()).then(|| len.checked_mul(size_of::<U>()))??;
        // An empty trailing array still requires U alignment but occupies no bytes.
        let ptr = span::<[U; 0]>(self.1, self.2, off, bytes)?.cast::<U>();
        Some(unsafe { from_raw_parts(ptr.as_ptr(), len) })
    }
    #[inline(always)]
    pub(crate) fn slice<U: ShmPod>(&self, off: usize, len: usize) -> Option<&'a [U]> {
        unsafe { self.slice_raw(off, len) }
    }
    #[inline(always)]
    pub(crate) fn subview<U: ShmPod>(&self, off: usize, len: usize) -> Option<View<'a, U>> {
        let hdr = span::<U>(self.1, self.2, off, len)?;
        Some(View(unsafe { hdr.as_ref() }, hdr.cast(), len))
    }
    #[inline(always)]
    pub(crate) fn offset(&self, bytes: usize) -> *mut u8 {
        self.1.as_ptr().wrapping_add(bytes)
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
// Active mapped region metadata published by the session owner on attach/detach.
static ACTIVE: AtomicPtr<Mapping> = AtomicPtr::new(ptr::null_mut());
#[inline(always)]
pub fn state_mapping() -> Option<(*mut u8, usize)> {
    unsafe { ACTIVE.load(Acquire).as_ref() }.map(|reg| (reg.ptr.as_ptr(), reg.len))
}
#[inline(always)]
pub fn contains(addr: u64, bytes: u64) -> bool {
    let (base, len) = some_or_return!(state_mapping(), false);
    let off = addr.wrapping_sub(base as u64);
    off <= len as u64 && bytes <= len as u64 - off
}
// One process-local owner. BASE publishes all validated views together.
// Only unsafe, quiescent teardown may end these session-long borrows.
pub(crate) struct LiveSlot<H: 'static, S: 'static, Q: 'static>(
    Bss<MaybeUninit<Region<H, S, Q>>>,
    AtomicPtr<Region<H, S, Q>>,
);
impl<H: 'static, S: 'static, Q: 'static> LiveSlot<H, S, Q> {
    pub(crate) const fn new() -> Self {
        let cell = Bss::new(MaybeUninit::uninit());
        Self(cell, AtomicPtr::new(ptr::null_mut()))
    }
    #[inline(always)]
    pub(crate) fn get(&self) -> Option<&'static Region<H, S, Q>> {
        unsafe { self.1.load(Acquire).as_ref() }
    }
    /// Keep session users quiescent until startup completes.
    pub(crate) unsafe fn publish(&self, region: Region<H, S, Q>) -> &'static Region<H, S, Q> {
        let out = unsafe { (*self.0 .0.get()).write(region) };
        ACTIVE.store(ptr::from_ref(&out.region).cast_mut(), Release);
        self.1.store(ptr::from_mut(out), Release);
        out
    }
    /// Requires quiescence, including all borrows, leases and concurrent startup.
    pub(crate) unsafe fn close(&self) {
        ACTIVE.store(Default::default(), Release);
        let ptr = self.1.swap(Default::default(), AcqRel);
        if !ptr.is_null() {
            unsafe { ptr.drop_in_place() };
        }
    }
}
pub(crate) struct Region<H: 'static, S: 'static, Q: 'static> {
    region: Mapping,
    header: &'static H,
    slots: &'static [UnsafeCell<S>],
    pub queue: Option<View<'static, Q>>,
    pub table: &'static [AtomicU64],
    pub created: bool,
    pub arena: Range<usize>,
}
impl<H: 'static, S: 'static, Q: 'static> core::ops::Deref for Region<H, S, Q> {
    type Target = H;
    fn deref(&self) -> &H {
        self.header
    }
}
impl<H: 'static, S: 'static, Q: 'static> Region<H, S, Q> {
    /// Relative payloads cannot wrap into the fixed header or slot table.
    #[inline(always)]
    pub(crate) fn payload<T>(&self, off: usize, len: usize) -> Option<NonNull<T>> {
        return_if!(off < self.arena.start + 16, None);
        span(self.region.ptr, self.region.len, off, len)
    }
    #[inline(always)]
    pub(crate) fn offset(&self, off: usize) -> *mut u8 {
        self.region.ptr.as_ptr().wrapping_add(off)
    }
    #[inline(always)]
    pub(crate) fn slot(&self, fd: i32) -> Option<&'static UnsafeCell<S>> {
        self.slots.get(fd as usize)
    }
    // Only aligned words in the arena, never the header or handler table.
    pub(crate) fn word(&self, off: usize) -> Option<&AtomicU64> {
        return_if!(off < self.arena.start, None);
        Some(unsafe { span::<AtomicU64>(self.region.ptr, self.region.len, off, 8)?.as_ref() })
    }
    pub(crate) fn arena_slice(&self, off: usize, len: usize) -> Option<ShmSlice<'static>> {
        return_if!(off < self.arena.start, None);
        let ptr = span::<u8>(self.region.ptr, self.region.len, off, len)?;
        Some(unsafe { ShmSlice::new(ptr.as_ptr(), len) })
    }
    #[cfg(target_os = "linux")]
    pub(crate) fn unlink_if_same(&self, path: &CStr) -> bool {
        let fd = Fd(segment(path, false, true));
        let same = |(_, id)| self.region.identity == id;
        fd.0 >= 0 && fd.info().is_some_and(same) && unlink(path) == 0
    }
    /// Attach and validate an optional queue view inside the mapped arena.
    /// # Safety: when `off != 0`, arena bytes at `off` hold an initialized shared `Q`.
    pub(crate) unsafe fn attach_queue(&mut self, off: usize, ok: fn(&View<Q>) -> bool) -> bool {
        return_if!(off == 0, true);
        let ptr = some_or_return!(self.payload::<Q>(off, size_of::<Q>()), false);
        self.queue = unsafe { View::from_region(ptr.cast(), self.region.len - off, 0) }.filter(ok);
        self.queue.is_some()
    }
    /// Initialize a private typed queue header and trailing slots in an arena allocation.
    /// # Safety: caller exclusively owns zeroed span at `at`, and `Q`/`U` are zero-valid.
    pub(crate) unsafe fn init_queue<U>(&mut self, at: usize, cnt: usize) -> Option<(&mut Q, &[U])> {
        let need = size_of::<Q>().saturating_add(cnt.saturating_mul(size_of::<U>()));
        let mut ptr = self.payload::<Q>(at, need)?;
        let tail = ptr.as_ptr().wrapping_add(1).cast();
        Some(unsafe { (ptr.as_mut(), from_raw_parts(tail, cnt)) })
    }
    /// Build a typed region over an open, bounds-checked mapping.
    /// # Safety: `(count, first)` fit in `region.len` with valid aligned `H`/`AtomicU64`/`S`.
    pub(crate) unsafe fn new(region: Mapping, created: bool, count: usize, first: usize) -> Self {
        let base = region.ptr.as_ptr();
        let raw = base.cast::<H>();
        let end = base.wrapping_add(first).cast::<UnsafeCell<S>>();
        let (header, table) = unsafe { (&*raw, from_raw_parts(raw.add(1).cast(), count)) };
        let slots = unsafe { from_raw_parts(end.sub(count), count) };
        Self {
            arena: first..region.len,
            region,
            header,
            slots,
            queue: None,
            table,
            created,
        }
    }
}
#[cfg(target_os = "linux")]
fn link_fd(fd: i32, path: &CStr) -> i32 {
    let mut buf = [0u8; 32];
    let mut num = core::fmt::NumBuffer::new();
    let digits = (fd as u32).format_into(&mut num).as_bytes();
    some_or_return!(
        crate::maps::join(&mut buf, &[b"/proc/self/fd/", digits]),
        -super::EINVAL as i32
    );
    unsafe {
        crate::sys!(
            SYS_LINKAT,
            AT_FDCWD,
            buf.as_ptr(),
            AT_FDCWD,
            path.as_ptr(),
            AT_SYMLINK_FOLLOW
        ) as i32
    }
}
// Open an existing segment, or initialize an unnamed Linux tmpfile before publishing `path`.
pub(crate) fn open<T>(
    path: &CStr,
    mode: i32,
    cap: usize,
    min: usize,
    mut build: impl FnMut(Mapping, bool) -> Option<T>,
) -> Result<T, i32> {
    let mut finish = |fd: i32, created: bool| {
        map(Fd(fd), if created { cap } else { 0 }, min)
            .ok()
            .and_then(|mapping| build(mapping, created))
            .ok_or(-super::EINVAL as i32)
    };
    if mode != 0 {
        let fd = segment(path, false, false);
        return_if!(fd >= 0, finish(fd, false));
        return_if!(mode == 1 || fd != -super::ENOENT as i32, Err(fd));
    }
    #[cfg(target_os = "macos")]
    {
        if mode == 0 {
            let _ = unlink(path);
        }
        let fd = segment(path, true, false);
        return_if!(
            fd == -super::EEXIST as i32 && mode == 3,
            open(path, 1, cap, min, build)
        );
        return_if!(fd < 0, Err(fd));
        finish(fd, true).inspect_err(|_| {
            let _ = unlink(path);
        })
    }
    #[cfg(target_os = "linux")]
    {
        let flags = O_TMPFILE | O_RDWR | O_CLOEXEC;
        let file = Fd(unsafe {
            crate::sys!(SYS_OPENAT, AT_FDCWD, c"/dev/shm".as_ptr(), flags, 0o600) as i32
        });
        return_if!(file.0 < 0, Err(file.0));
        let fd = super::linux::fcntl(file.0, F_DUPFD_CLOEXEC as usize, 0) as i32;
        return_if!(fd < 0, Err(fd));
        let value = finish(fd, true)?;
        if mode == 0 {
            let _ = unlink(path);
        }
        let rc = link_fd(file.0, path);
        return_if!(
            rc == -super::EEXIST as i32 && mode == 3,
            open(path, 1, cap, min, build)
        );
        return_if!(rc < 0, Err(rc));
        Ok(value)
    }
}
#[cfg(target_os = "linux")]
pub use super::linux::{close, munmap, unlink};
#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn shm_open(path: *const u8, flags: i32, ...) -> i32;
    fn shm_unlink(path: *const u8) -> i32;
    safe fn ftruncate(fd: i32, len: i64) -> i32;
    pub fn munmap(addr: *mut u8, len: usize) -> i32;
    pub safe fn close(fd: i32) -> i32;
    pub(crate) fn mmap(addr: *mut u8, len: usize, pr: i32, fl: i32, fd: i32, off: i64) -> *mut u8;
}
pub(crate) struct Fd(pub(crate) i32);
impl Drop for Fd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            let _ = close(self.0);
        }
    }
}
#[derive(Debug, PartialEq)]
pub(crate) struct Mapping {
    pub(crate) ptr: NonNull<u8>,
    pub(crate) len: usize,
    pub(crate) identity: (u64, u64),
}
impl Drop for Mapping {
    fn drop(&mut self) {
        // Only successful mappings transfer ownership here.
        unsafe { munmap(self.ptr.as_ptr(), self.len) };
    }
}
impl Fd {
    pub(crate) fn info(&self) -> Option<(usize, (u64, u64))> {
        let st = super::os::stat(self.0, c"", 0).ok()?;
        Some((usize::try_from(st[5] as i64).ok()?, (st[0], st[1])))
    }
}
pub(crate) const MAP_FAILED: i32 = -1;
pub(crate) const BAD_SIZE: i32 = -2;
/// Consume fd, including on failure. A name can become visible before
/// ftruncate and mmap alone would allow SIGBUS on the first header access.
pub(crate) fn map(file: Fd, create: usize, min: usize) -> Result<Mapping, i32> {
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
    let raw = unsafe { mmap(ptr::null_mut(), len, prot, MAP_SHARED, fd, 0) };
    #[cfg(target_os = "linux")]
    let raw = unsafe { crate::sys!(SYS_MMAP, 0, len, prot, MAP_SHARED, fd, 0) } as *mut u8;
    let ok = |ptr: &NonNull<u8>| ptr.as_ptr().addr() < (-4095isize) as usize;
    let ptr = NonNull::new(raw).filter(ok).ok_or(MAP_FAILED)?;
    Ok(Mapping { ptr, len, identity })
}
// EPERM still denotes a live PID. Only ESRCH permits reclamation.
pub fn dead(pid: i32) -> bool {
    #[cfg(target_os = "linux")]
    return super::linux::kill(pid, 0) == -(ESRCH as isize);
    #[cfg(target_os = "macos")]
    return super::os::kill(pid, 0) < 0 && super::host_errno() == ESRCH;
}
// Decision: runtime only opens/closes /dev/shm/<name>; no /tmp lock files.
pub fn segment(path: &CStr, create: bool, ro: bool) -> i32 {
    let flags = if create {
        O_CREAT | O_EXCL | O_RDWR
    } else if ro {
        O_RDONLY
    } else {
        O_RDWR
    };
    #[cfg(target_os = "linux")]
    return unsafe {
        crate::sys!(
            SYS_OPENAT,
            AT_FDCWD,
            path.as_ptr(),
            flags | O_CLOEXEC | O_NOFOLLOW,
            0o600
        ) as i32
    };
    #[cfg(target_os = "macos")]
    {
        let fd = unsafe { shm_open(path.as_ptr().cast(), flags, 0o600u32) };
        return_if!(fd < 0, -super::host_errno());
        return_if!(unsafe { fcntl(fd, F_SETFD, FD_CLOEXEC) } >= 0, fd);
        let err = -super::host_errno();
        drop(Fd(fd));
        err
    }
}
#[cfg(target_os = "macos")]
pub fn unlink(path: &CStr) -> i32 {
    unsafe { shm_unlink(path.as_ptr().cast()) }
}
#[test]
fn reject_unsized_shm_before_mapping() -> Result<(), i32> {
    extern "C" {
        fn dup(fd: i32) -> i32;
    }
    extern crate std;
    let pre = if cfg!(target_os = "linux") {
        "/dev/shm/bpftime-"
    } else {
        "/bpftime-"
    };
    let name = std::ffi::CString::new(std::format!("{pre}{}", std::process::id()))
        .map_err(|_| -super::EINVAL as i32)?;
    let path = name.as_c_str();
    unsafe {
        let fd = segment(path, true, false);
        assert!(fd >= 0);
        #[cfg(target_os = "linux")]
        let ro = segment(path, false, true);
        assert_eq!(unlink(path), 0);
        assert_eq!(map(Fd(dup(fd)), 0, 1), Err(BAD_SIZE));
        assert_eq!(map(Fd(-1), 0, 1), Err(-super::EBADF));
        let mapping = map(Fd(dup(fd)), 4096, 1)?;
        let Mapping { ptr, len, .. } = mapping;
        assert!(len >= 4096);
        let view = View::<u64>::from_region(ptr, len, len - 24).ok_or(BAD_SIZE)?;
        assert!(view.slice::<u64>(8, 2).is_some());
        for (off, count) in [(8, 3), (9, 1), (8, usize::MAX)] {
            assert!(view.slice::<u64>(off, count).is_none());
        }
        assert!(view.slice::<AtomicU8>(usize::MAX, 0).is_none());
        #[cfg(target_os = "linux")]
        {
            let high = crate::sys!(SYS_FCNTL, ro, F_DUPFD_CLOEXEC, 128) as i32;
            drop(Fd(ro));
            let file = Fd(high);
            assert_eq!(file.info().map(|info| info.0), Some(len));
            assert_eq!(map(file, 0, 1), Err(MAP_FAILED));
            let flags = crate::sys!(SYS_FCNTL, high, F_GETFD);
            assert_eq!(flags, -(super::EBADF as isize));
        }
        assert_eq!(map(Fd(fd), 0, len + 1), Err(BAD_SIZE));
        ptr.as_ptr().add(4095).write_volatile(1);
        assert_eq!(ptr.as_ptr().add(4095).read_volatile(), 1);
    }
    Ok(())
}
#[cfg(target_os = "linux")]
#[test]
fn atomic_publish_hides_uninitialized_segment() -> Result<(), i32> {
    extern crate std;
    const SENTINEL: u64 = 0x5152_5354_5556_5758;
    let name = std::ffi::CString::new(std::format!(
        "/dev/shm/bpftime-atomic-{}",
        std::process::id()
    ))
    .map_err(|_| -super::EINVAL as i32)?;
    let path = name.as_c_str();
    let _ = unlink(path);
    assert_eq!(
        open(path, 0, 4096, 8, |_, _| None::<Mapping>),
        Err(-super::EINVAL as i32)
    );
    assert_eq!(segment(path, false, true), -super::ENOENT as i32);
    let published = open(path, 0, 4096, 8, |mapping, created| {
        assert!(created);
        unsafe {
            mapping
                .ptr
                .cast::<AtomicU64>()
                .as_ref()
                .store(SENTINEL, Release)
        };
        Some(mapping)
    })?;
    // A failed replacement must preserve the already-published initialized segment.
    assert_eq!(
        open(path, 0, 4096, 8, |_, _| None::<Mapping>),
        Err(-super::EINVAL as i32)
    );
    let observed = open(path, 3, 4096, 8, |mapping, created| {
        assert!(!created);
        Some(unsafe { mapping.ptr.cast::<AtomicU64>().as_ref().load(Acquire) })
    })?;
    assert_eq!(observed, SENTINEL);
    drop(published);
    assert_eq!(unlink(path), 0);
    Ok(())
}
