// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]

#[cfg(target_os = "linux")]
use crate::Addr;
use crate::Str;

// Rust stable has no extern thread_local. Match attach_callback.h's initial-exec
// accesses so the first callback never needs a dynamic TLS allocation.
#[macro_export]
macro_rules! tls {
    ($name:literal, $ty:ty) => {{
        let ptr: *mut $ty;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        core::arch::asm!("mov {p}, qword ptr fs:0", concat!("add {p}, qword ptr [rip + ", $name, "@gottpoff]"),
            p=out(reg) ptr, options(nostack, readonly));
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        core::arch::asm!(concat!("adrp {p}, :gottprel:",$name),
            concat!("ldr {p}, [{p}, #:gottprel_lo12:",$name,"]"),
            "mrs {t}, tpidr_el0", "add {p}, {p}, {t}", p=out(reg) ptr, t=out(reg) _, options(nostack,readonly));
        #[cfg(all(target_os = "linux", target_arch = "riscv64"))]
        core::arch::asm!(concat!("la.tls.ie {0}, ", $name), "add {0}, {0}, tp",out(reg) ptr,options(nostack,readonly));
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        core::arch::asm!(concat!("mov rdi, [rip + _", $name, "@TLVP]"), "call [rdi]",
            lateout("rax") ptr, clobber_abi("C"));
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        core::arch::asm!(concat!("adrp x0, _", $name, "@TLVPPAGE"),
            concat!("ldr x0, [x0, _", $name, "@TLVPPAGEOFF]"),
            "ldr x8, [x0]", "blr x8", lateout("x0") ptr, clobber_abi("C"));
        ptr
    }}
}

// Native clients can supply the suppression flag declared in attach_callback.h.
#[cfg(target_os = "linux")]
core::arch::global_asm!(
    ".pushsection .bss",
    ".weak process_attach_callbacks_suppressed",
    "process_attach_callbacks_suppressed: .zero 1",
    ".popsection"
);
#[cfg(target_os = "macos")]
core::arch::global_asm!(
    ".zerofill __DATA,__bss,_process_attach_callbacks_suppressed,1,0",
    ".globl _process_attach_callbacks_suppressed"
);
extern "C" {
    pub static process_attach_callbacks_suppressed: core::sync::atomic::AtomicBool;
}

#[cfg(target_os = "linux")]
#[macro_use]
mod linux_raw {
    use super::{super::elf, *};
    use crate::{Id, Path};
    use core::ffi::CStr;
    pub const O_CLOEXEC: i32 = 0x80000;
    pub const ENOENT: i32 = 2;
    pub const EIO: i32 = 5;
    pub const ENOMEM: i32 = 12;
    pub const EBUSY: i32 = 16;
    pub const EEXIST: i32 = 17;
    pub const EINVAL: i32 = 22;
    pub const ENOSPC: i32 = 28;
    pub const EOPNOTSUPP: i32 = 95;
    pub const ENOSYS: i64 = 38;
    pub const EXE: &CStr = c"/proc/self/exe";

    /// Return kernel errors without touching the host thread's errno.
    /// # Safety
    /// Arguments and pointed-to storage must satisfy the selected syscall's ABI.
    #[inline(always)]
    pub unsafe fn raw(nr: usize, [a, b, c, d, e, f]: [usize; 6]) -> isize {
        let rc: isize;
        unsafe {
            #[cfg(target_arch = "x86_64")]
            core::arch::asm!("syscall", inlateout("rax") nr => rc, in("rdi") a,
            in("rsi") b, in("rdx") c, in("r10") d, in("r8") e, in("r9") f,
            lateout("rcx") _, lateout("r11") _);
            #[cfg(target_arch = "aarch64")]
            core::arch::asm!("svc #0", in("x8") nr, inlateout("x0") a => rc,
            in("x1") b, in("x2") c, in("x3") d, in("x4") e, in("x5") f);
            #[cfg(target_arch = "riscv64")]
            core::arch::asm!("ecall", in("a7") nr, inlateout("a0") a => rc,
            in("a1") b, in("a2") c, in("a3") d, in("a4") e, in("a5") f);
        }
        rc
    }

    // Linux syscall numbers on x86-64 and asm-generic (arm64, riscv64).
    #[macro_export]
    macro_rules! linux {
        ($x:literal, $a:literal, $($arg:expr),+) => {
            $crate::sys::raw::raw(if cfg!(target_arch="x86_64") {$x} else {$a}, [$($arg as usize),+])
        };
    }

    pub fn pid() -> i32 {
        unsafe { linux!(39, 172, 0, 0, 0, 0, 0, 0) as i32 }
    }
    pub use pid as getpid;

    /// # Safety
    /// Arguments and pointed-to storage must satisfy the selected syscall's ABI.
    pub unsafe fn syscall(nr: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 {
        unsafe { raw(nr as usize, [a, b, c, d, e, f].map(|v| v as usize)) as i64 }
    }
    pub fn readlink(path: &CStr, buf: &mut [u8]) -> isize {
        let (p, dst, n) = (path.as_ptr(), buf.as_mut_ptr(), buf.len());
        unsafe { linux!(267, 78, -100isize, p, dst, n, 0, 0) }
    }
    pub fn tgkill(pid: i32, tid: u32, sig: i32) -> isize {
        unsafe { linux!(234, 131, pid, tid, sig, 0, 0, 0) }
    }
    pub fn getcpu(cpu: &mut u32, node: &mut u32) -> i32 {
        unsafe { linux!(309, 168, &raw mut *cpu, &raw mut *node, 0, 0, 0, 0) as i32 }
    }
    pub fn clock_gettime(id: i32, ts: &mut [u64; 2]) -> i32 {
        unsafe { linux!(228, 113, id, &raw mut *ts, 0, 0, 0, 0) as i32 }
    }
    pub fn getrandom(buf: &mut [u8], flags: usize) -> isize {
        unsafe { linux!(318, 278, buf.as_mut_ptr(), buf.len(), flags, 0, 0, 0) }
    }

    pub fn euid() -> u32 {
        unsafe { linux!(107, 175, 0, 0, 0, 0, 0, 0) as u32 }
    }

    pub fn tid() -> i32 {
        unsafe { linux!(186, 178, 0, 0, 0, 0, 0, 0) as i32 }
    }

    pub fn nofile_limit() -> Option<usize> {
        let mut limit = [0usize; 2];
        let rc = unsafe { linux!(97, 163, 7, limit.as_mut_ptr(), 0, 0, 0, 0) };
        (rc == 0).then_some(limit[0])
    }

    pub fn vm_read(pid: i32, addr: u64, buf: &mut [u8]) -> bool {
        let s = [buf.as_mut_ptr() as usize, buf.len()];
        unsafe { crate::sys::os::transfer(pid, &[s], [addr as usize, s[1]], false) == s[1] }
    }

    /// Change protections without writing the host thread's errno.
    /// # Safety
    /// The caller owns the page-aligned range and must restore host permissions
    /// before giving up exclusive access to the code being patched.
    pub unsafe fn mprotect(addr: Addr, len: usize, prot: i32) -> i32 {
        unsafe { linux!(10, 226, addr, len, prot, 0, 0, 0) as i32 }
    }

    type PhdrCb = unsafe extern "C" fn(&elf::Module, usize, Addr) -> i32;
    unsafe extern "C" {
        pub fn dlopen(path: Str, flags: i32) -> Addr;
        pub fn dlmopen(ns: isize, path: Str, flags: i32) -> Addr;
        pub fn dlsym(handle: Addr, name: Str) -> Addr;
        fn dlclose(handle: Addr) -> i32;
        pub fn realpath(path: Str, buf: &mut [u8; 4096]) -> Str;
        pub fn dladdr(addr: Addr, info: &mut elf::DlInfo) -> i32;
        pub fn dl_iterate_phdr(v: PhdrCb, data: Addr) -> i32;
        pub fn raise(sig: i32) -> i32;
        pub fn sigaction(s: i32, a: *const core::ffi::c_void, o: *mut core::ffi::c_void) -> i32;
        #[cfg(target_arch = "aarch64")]
        fn __clear_cache(begin: usize, end: usize);
        #[cfg(target_arch = "riscv64")]
        fn __riscv_flush_icache(start: usize, end: usize, flags: usize) -> i32;
    }

    /// # Safety
    /// `arg` must satisfy the kernel ABI for `req` (including valid pointee memory
    /// if `req` treats `arg` as a pointer).
    pub unsafe fn ioctl_arg(fd: i32, req: usize, arg: usize) -> i32 {
        unsafe { linux!(16, 29, fd, req, arg, 0, 0, 0) as i32 }
    }
    /// # Safety
    /// `attr` must contain a valid `perf_event_attr` whose `size` field
    /// (zero meaning `PERF_ATTR_SIZE_VER0`, 64 bytes) fits within the slice.
    pub unsafe fn perf_event_open(attr: &[u64], p: i32, c: i32, g: i32, f: usize) -> isize {
        return_if!(attr.is_empty(), -EINVAL as isize);
        let size = (attr[0] >> 32) as usize;
        let need = if size == 0 { 64 } else { size };
        return_if!(need > core::mem::size_of_val(attr), -EINVAL as isize);
        unsafe { linux!(298, 241, attr.as_ptr(), p, c, g, f, 0) }
    }
    /// RISC-V needs the Linux all-hart flush; generic `__clear_cache` can be a no-op.
    ///
    /// # Safety
    /// `[addr, addr + len)` must be a valid, mapped instruction range.
    pub unsafe fn flush_icache(_addr: usize, _len: usize) {
        let _end = some_or_return!(_addr.checked_add(_len));
        #[cfg(any(target_arch = "aarch64", target_arch = "riscv64"))]
        unsafe {
            #[cfg(target_arch = "aarch64")]
            __clear_cache(_addr, _end);
            #[cfg(target_arch = "riscv64")]
            __riscv_flush_icache(_addr, _end, 0);
        }
    }
    /// Rust cannot dereference a null pointer, even when page zero is mapped.
    /// # Safety
    /// `page` must be writable for `count` NOP bytes and the entire jump sequence.
    #[cfg(target_arch = "x86_64")]
    pub unsafe fn write_page(page: *mut u8, count: usize, jump: &[u8; 13]) {
        unsafe {
            core::arch::asm!("rep stosb", "mov rcx, 13", "rep movsb",
                inout("rdi") page => _, inout("rcx") count => _,
                in("al") 0x90u8, inout("rsi") jump.as_ptr() => _, options(nostack))
        };
    }

    pub struct DlHandle(Addr);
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
        pub unsafe fn from_raw(handle: Addr) -> Option<Self> {
            (!handle.is_null()).then(|| Self(handle))
        }
        pub fn as_raw(&self) -> Addr {
            self.0
        }
    }
    impl Drop for DlHandle {
        fn drop(&mut self) {
            unsafe { dlclose(self.0) };
        }
    }

    pub fn close(fd: i32) -> i32 {
        unsafe { linux!(3, 57, fd, 0, 0, 0, 0, 0) as i32 }
    }
    /// # Safety
    /// `p..p+len` must be a live mapped range no longer referenced.
    pub unsafe fn munmap(p: *mut u8, len: usize) {
        unsafe { linux!(11, 215, p, len, 0, 0, 0, 0) };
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

    pub fn id(path: &CStr) -> Option<Id> {
        // QEMU user mode redirects open of /proc/self/exe to the guest, but a
        // pathname stat can identify the emulator. O_PATH needs no read access.
        let st = if path == EXE {
            let fd = OwnedFd::open(path, 0x200000)?; // O_PATH
            stat(fd.as_raw(), c"")?
        } else {
            stat(-100, path)?
        };
        Some(stat_id(&st))
    }

    pub fn stat_id(&[d, ino, ..]: &[u64; 18]) -> Id {
        let major = (d >> 8 & 0xfff) | (d >> 32 & 0xfffff000);
        [ino, major, (d & 0xff) | (d >> 12 & 0xffffff00)]
    }

    pub fn symbol(path: &CStr, base: usize, name: &CStr) -> Option<usize> {
        let fd = OwnedFd::open(path, 0)?;
        let len = stat(fd.as_raw(), c"")?[6] as usize;
        (64..=isize::MAX as usize).contains(&len).then_some(())?;
        let map = unsafe { MappedRegion::map(0, len, 1, 2, fd.as_raw()) }?;
        drop(fd);
        let ptr = core::ptr::NonNull::new(map.as_ptr())?;
        // The private view outlives the file but not its mapping.
        let bytes = unsafe { core::slice::from_raw_parts(ptr.as_ptr(), len) };
        let bias = if bytes.get(16) == Some(&2) { 0 } else { base };
        bias.checked_add(elf::lookup(bytes, name.to_bytes_with_nul(), false)?)
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn page_zero_layout() {
        let mut page = [0; 4096];
        let jump = [0x50, 0x48, 0xb8, 1, 2, 3, 4, 5, 6, 7, 8, 0xff, 0xe0];
        unsafe { write_page(page.as_mut_ptr(), 512, &jump) };
        assert_eq!(&page[..512], &[0x90; 512]);
        assert_eq!(&page[512..525], &jump);
        assert_eq!(page[525], 0);
    }
    #[test]
    fn lookup_failures_preserve_errno() {
        let missing = c"/proc/self/exe/missing";
        errno_slot().set(123);
        assert_eq!(id(missing), None);
        assert_eq!(symbol(missing, 0, c"missing"), None);
        assert_eq!(errno(), 123);
    }
}
#[cfg(target_os = "linux")]
pub use linux_raw::*;

unsafe extern "C" {
    pub fn getenv(name: Str) -> Str;
    pub safe fn getpagesize() -> i32;
    pub safe fn sysconf(name: i32) -> isize;
    pub safe fn atexit(f: extern "C" fn()) -> i32;
    pub(crate) safe fn getuid() -> u32;
    pub(crate) safe fn getgid() -> u32;
    #[cfg(target_os = "linux")]
    pub(crate) safe fn getauxval(key: usize) -> usize;
    #[cfg_attr(target_os = "linux", link_name = "__errno_location")]
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    fn errno_ptr() -> *mut core::cell::Cell<i32>;
}
pub fn errno_slot() -> &'static core::cell::Cell<i32> {
    unsafe { &*errno_ptr() }
}
pub fn errno() -> i32 {
    errno_slot().get()
}
#[cfg(target_os = "macos")]
unsafe extern "C" {
    pub safe fn getpid() -> i32;
    pub fn munmap(addr: *mut u8, len: usize) -> i32;
    #[link_name = "close"]
    fn raw_close(fd: i32) -> i32;
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
}
#[cfg(target_os = "macos")]
pub fn close(fd: i32) -> i32 {
    unsafe { raw_close(fd) }
}

#[repr(transparent)]
pub struct OwnedFd(i32);
impl OwnedFd {
    /// # Safety
    /// A nonnegative result must transfer sole ownership of an open descriptor.
    pub unsafe fn from_raw(fd: i32) -> Option<Self> {
        (fd >= 0).then(|| Self(fd))
    }
    pub fn as_raw(&self) -> i32 {
        self.0
    }
    pub fn into_raw(self) -> i32 {
        core::mem::ManuallyDrop::new(self).0
    }
    #[cfg(target_os = "linux")]
    pub fn open(path: &core::ffi::CStr, flags: i32) -> Option<Self> {
        let f = flags | O_CLOEXEC;
        unsafe { Self::from_raw(linux!(257, 56, -100isize, path.as_ptr(), f, 0, 0, 0) as i32) }
    }
    #[cfg(target_os = "linux")]
    pub fn read(&self, buf: &mut [u8]) -> usize {
        loop {
            let n = unsafe { linux!(0, 63, self.0, buf.as_mut_ptr(), buf.len(), 0, 0, 0) };
            return_if!(n != -4, n.max(0) as usize);
        }
    }
    #[cfg(target_os = "linux")]
    pub fn entries(&self, mut visit: impl FnMut(&core::ffi::CStr)) {
        let mut buf = [0u8; 4096];
        while let n @ 1.. = unsafe { linux!(217, 61, self.0, buf.as_mut_ptr(), buf.len(), 0, 0, 0) }
        {
            let mut data = buf.get(..n as usize).unwrap_or_default();
            core::iter::from_fn(|| {
                let len = u16::from_ne_bytes(data.get(16..18)?.try_into().ok()?);
                core::ffi::CStr::from_bytes_until_nul(
                    data.split_off(..usize::from(len))?.get(19..)?,
                )
                .ok()
            })
            .for_each(&mut visit);
        }
    }
}
impl Drop for OwnedFd {
    fn drop(&mut self) {
        close(self.0);
    }
}

pub struct MappedRegion(*mut u8, usize);
// SAFETY: A process-wide mapping has no safe dereference methods and Drop unmaps once via `&mut self`.
unsafe impl Send for MappedRegion {}
unsafe impl Sync for MappedRegion {}
#[cfg(target_os = "linux")]
impl MappedRegion {
    /// # Safety
    /// Fixed mappings must not replace live storage. Page zero is a valid trampoline.
    pub unsafe fn try_map(
        a: usize,
        n: usize,
        p: i32,
        f: i32,
        d: i32,
        o: usize,
    ) -> Result<Self, i32> {
        let p = unsafe { linux!(9, 222, a, n, p, f, d, o) };
        return_if!(p < 0, Err(p as i32));
        Ok(Self(p as *mut u8, n))
    }
}
impl MappedRegion {
    pub fn writable(len: usize) -> Result<Self, i32> {
        const FLAGS: i32 = if cfg!(target_os = "linux") {
            0x22
        } else {
            0x1002
        };
        unsafe { Self::map(0, len, 3, FLAGS, -1) }
            .filter(|m| !m.0.is_null())
            .ok_or(-super::ENOMEM as i32)
    }
    /// # Safety
    /// Fixed mappings must not replace live storage. Page zero is a valid trampoline.
    pub unsafe fn map(addr: usize, len: usize, prot: i32, flags: i32, fd: i32) -> Option<Self> {
        #[cfg(target_os = "linux")]
        return unsafe { Self::try_map(addr, len, prot, flags, fd, 0) }.ok();
        #[cfg(target_os = "macos")]
        let p = unsafe { mmap(addr as *mut u8, len, prot, flags, fd, 0) };
        #[cfg(target_os = "macos")]
        (!p.is_null() && p.addr() < (-4095isize) as usize).then(|| Self(p, len))
    }
    pub fn as_ptr(&self) -> *mut u8 {
        self.0
    }
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.1
    }
    pub fn leak(self) -> usize {
        core::mem::ManuallyDrop::new(self).0 as usize
    }
}
impl Drop for MappedRegion {
    fn drop(&mut self) {
        unsafe { munmap(self.0, self.1) };
    }
}
