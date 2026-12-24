// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::{elf, Addr, Id, Path};
pub use crate::sys::{
    invoke, raw, Hook, MappedRegion, OwnedFd, EBUSY, EEXIST, EINVAL, EIO, ENOENT, ENOMEM, ENOSPC,
    ENOSYS, EOPNOTSUPP,
};
use core::ffi::CStr;

pub const O_CLOEXEC: i32 = 0x80000;

/// Change protections without writing the host thread's errno.
///
/// # Safety
/// The caller owns the page-aligned range and must restore host permissions
/// before giving up exclusive access to the code being patched.
#[inline]
pub unsafe fn mprotect(addr: Addr, len: usize, prot: i32) -> i32 {
    unsafe { linux!(10, 226, addr, len, prot, 0, 0, 0) as i32 }
}

extern "C" {
    fn dlopen(path: super::Str, flags: i32) -> super::Addr;
    fn dlclose(handle: super::Addr) -> i32;
}

pub struct DlHandle(super::Addr);

// SAFETY: The loader reference is process-wide. Only the loader accesses
// the opaque pointer, and Drop releases the reference exactly once.
unsafe impl Send for DlHandle {}
unsafe impl Sync for DlHandle {}

impl DlHandle {
    /// # Safety
    /// The library must be safe to initialize here and unload on any thread.
    pub unsafe fn open(path: &CStr, flags: i32) -> Option<Self> {
        unsafe { Self::from_raw(dlopen(path.as_ptr(), flags)) }
    }

    /// # Safety
    /// Transfer one successful dlopen reference, or pass null on failure.
    /// The library must be safe to unload on any thread.
    pub unsafe fn from_raw(handle: super::Addr) -> Option<Self> {
        (!handle.is_null()).then(|| Self(handle))
    }
    pub fn as_raw(&self) -> super::Addr {
        self.0
    }
}
impl Drop for DlHandle {
    fn drop(&mut self) {
        unsafe { dlclose(self.0) };
    }
}

impl OwnedFd {
    pub fn open(path: &CStr, flags: i32) -> Option<Self> {
        let flags = flags | O_CLOEXEC;
        let p = path.as_ptr();
        unsafe { Self::from_raw(linux!(257, 56, -100isize, p, flags, 0, 0, 0) as i32) }
    }
    pub fn entries(&self, mut visit: impl FnMut(&CStr)) {
        let mut buf = [0u8; 4096];
        let fd = self.as_raw();
        while let n @ 1.. = unsafe { linux!(217, 61, fd, buf.as_mut_ptr(), buf.len(), 0, 0, 0) } {
            let mut data = buf.get(..n as usize).unwrap_or_default();
            // linux_dirent64: reclen at 16, d_name at 19.
            core::iter::from_fn(|| {
                let len = u16::from_ne_bytes(data.get(16..18)?.try_into().ok()?);
                CStr::from_bytes_until_nul(data.split_off(..usize::from(len))?.get(19..)?).ok()
            })
            .for_each(&mut visit);
        }
    }

    pub fn read(&self, buf: &mut [u8]) -> usize {
        read(self.as_raw(), buf)
    }
}

pub fn with_file<T>(path: &CStr, flags: i32, visit: impl FnOnce(i32) -> T) -> Option<T> {
    OwnedFd::open(path, flags).map(|fd| visit(fd.as_raw()))
}

pub fn read(fd: i32, buf: &mut [u8]) -> usize {
    unsafe { linux!(0, 63, fd, buf.as_mut_ptr(), buf.len(), 0, 0, 0) }.max(0) as usize
}

// Most maps records fit in the stack window. Only long paths and map_files
// resolution need a separate mapping.
#[derive(Default)]
pub struct LongPath(Option<MappedRegion>);
impl LongPath {
    pub fn get(&mut self) -> Option<&mut Path> {
        if self.0.is_none() {
            self.0 = MappedRegion::writable(size_of::<Path>()).ok();
        }
        // Private anonymous storage, borrowed only until the next mutable access.
        unsafe { self.0.as_ref()?.as_ptr().cast::<Path>().as_mut() }
    }
}

// LP64 newfstatat: dev, ino and size are at byte offsets 0, 8 and 48.
pub fn stat(fd: i32, path: &CStr) -> Option<[u64; 18]> {
    let mut st = [0u64; 18];
    let flags = if fd >= 0 { 0x1000 } else { 0 }; // AT_EMPTY_PATH
    let rc = unsafe { linux!(262, 79, fd, path.as_ptr(), st.as_mut_ptr(), flags, 0, 0) };
    (rc == 0).then_some(st)
}

pub(crate) const EXE: &CStr = c"/proc/self/exe";

pub fn id(path: &CStr) -> Option<Id> {
    // QEMU user mode redirects open of /proc/self/exe to the guest, but a
    // pathname stat can identify the emulator. O_PATH needs no read access.
    let st = if path == EXE {
        const O_PATH: i32 = 0x200000;
        let fd = OwnedFd::open(path, O_PATH)?;
        stat(fd.as_raw(), c"")?
    } else {
        stat(-100, path)?
    };
    Some(stat_id(&st))
}
pub fn stat_id(&[d, ino, ..]: &[u64; 18]) -> Id {
    let major = (d >> 8 & 0xfff) | (d >> 32 & 0xfffff000);
    let minor = (d & 0xff) | (d >> 12 & 0xffffff00);
    [ino, major, minor]
}

pub fn symbol(path: &CStr, base: usize, name: &CStr) -> Option<usize> {
    // The private view outlives the file but not its mapping.
    unsafe {
        let fd = OwnedFd::open(path, 0)?;
        let len = stat(fd.as_raw(), c"")?[6] as usize;
        (64..=isize::MAX as usize).contains(&len).then_some(())?;
        let map = MappedRegion::map(0, len, 1, 2, fd.as_raw())?;
        drop(fd);
        let ptr = core::ptr::NonNull::new(map.as_ptr())?;
        let bytes = core::slice::from_raw_parts(ptr.as_ptr(), len);
        let bias = if bytes.get(16) == Some(&2) { 0 } else { base };
        bias.checked_add(elf::lookup(bytes, name.to_bytes_with_nul(), false)?)
    }
}

pub type Argv = *mut super::Str;
pub type Main = unsafe extern "C" fn(i32, Argv, Argv) -> i32;
pub type Start = unsafe extern "C" fn(Main, i32, Argv, Addr, Addr, Addr, Addr) -> i32;

/// Resolve RTLD_NEXT in the interposing object. The server prepares before
/// libc startup. The other libraries defer initialization until host main.
#[macro_export]
macro_rules! preload_main {
    ($lookup:path $(, before = $prepare:expr)? $(, main = $original:ident, $skip:expr, $init:expr)?) => {
        $(
            static $original: core::sync::atomic::AtomicPtr<core::ffi::c_void> =
                core::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

            #[no_mangle]
            unsafe extern "C" fn bpftime_hooked_main(argc: i32, argv: $crate::linux::Argv, envp: $crate::linux::Argv) -> i32 {
                $init;
                let main: $crate::linux::Main = unsafe { core::mem::transmute($original.load(core::sync::atomic::Ordering::Acquire)) };
                unsafe { main(argc, argv, envp) }
            }
        )?

        #[no_mangle]
        unsafe extern "C" fn __libc_start_main(
            main: $crate::linux::Main,
            argc: i32,
            argv: $crate::linux::Argv,
            init: $crate::Addr,
            fini: $crate::Addr,
            rtld_fini: $crate::Addr,
            stack: $crate::Addr,
        ) -> i32 {
            let symbol = unsafe { $lookup(usize::MAX as $crate::Addr, c"__libc_start_main".as_ptr()) };
            let start: Option<$crate::linux::Start> = unsafe { core::mem::transmute(symbol) };
            let start = $crate::some_or_return!(start, -1);
            $($prepare;)?
            $(
                $original.store(main as $crate::Addr, core::sync::atomic::Ordering::Release);
                let arg = (argc > 0 && !argv.is_null() && !unsafe { (*argv).is_null() })
                    .then(|| unsafe { core::ffi::CStr::from_ptr(*argv) });
                let main = if $skip(arg) { main } else { bpftime_hooked_main };
            )?
            unsafe { start(main, argc, argv, init, fini, rtld_fini, stack) }
        }
    };
}
