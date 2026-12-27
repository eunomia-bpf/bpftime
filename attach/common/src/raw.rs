// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]

use crate::{Addr, Str};

pub type Helper = unsafe extern "C" fn(u64, u64, u64, u64, u64) -> u64;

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

/// # Safety
/// The registration callback must accept the supplied context and helper addresses.
pub unsafe fn register_helpers(
    reg: unsafe extern "C" fn(Addr, u32, Str, Addr) -> i32,
    ctx: Addr,
    [arg, ret, value]: [Helper; 3],
) -> i32 {
    for (id, name, f) in [
        (183, c"bpf_get_func_arg", arg),
        (184, c"bpf_get_func_ret_id", ret),
        (186, c"bpf_get_retval", value),
    ] {
        let rc = unsafe { reg(ctx, id, name.as_ptr(), f as Addr) };
        return_if!(rc != 0, rc);
    }
    0
}
#[cfg(target_os = "linux")]
mod linux_raw {
    use super::*;
    #[cfg(feature = "uprobe")]
    use crate::uprobe;
    use crate::{elf, Id, Path};
    use core::ffi::CStr;
    pub const O_CLOEXEC: i32 = 0x80000;
    pub const ENOENT: i32 = 2;
    pub const EIO: i32 = 5;
    pub const ENOMEM: i32 = 12;
    pub const EBUSY: i32 = 16;
    pub const EEXIST: i32 = 17;
    pub const EINVAL: i32 = 22;
    pub const ENOSPC: i32 = 28;
    pub const ENOSYS: i64 = 38;
    pub const EOPNOTSUPP: i32 = 95;
    pub(crate) const EXE: &CStr = c"/proc/self/exe";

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
            $crate::sys::raw(if cfg!(target_arch="x86_64") {$x} else {$a}, [$($arg as usize),+])
        };
    }
    // Both ends of the trampoline use the same ten-word C ABI.
    #[macro_export]
    macro_rules! syscall_entry {
        ($(#[$attr:meta])* $name:ident($call:ident) $body:block) => {
            $(#[$attr])*
            extern "C" fn $name(nr: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64,
                                ip: i64, sp: i64, bp: i64) -> i64 {
                let $call = [nr, a, b, c, d, e, f, ip, sp, bp];
                $body
            }
        };
    }
    pub type Hook = Option<extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64>;
    /// # Safety
    /// The pointer must be null or a live syscall hook with the trampoline ABI.
    #[inline]
    pub unsafe fn invoke(ptr: *mut (), call: &[i64; 10]) -> i64 {
        let [nr, a, b, c, d, e, f, ip, sp, bp] = *call;
        let hook = unsafe { core::mem::transmute::<*mut (), Hook>(ptr) };
        hook.map_or(-ENOSYS, |hook| hook(nr, a, b, c, d, e, f, ip, sp, bp))
    }
    #[inline]
    pub fn pid() -> i32 {
        unsafe { linux!(39, 172, 0, 0, 0, 0, 0, 0) as i32 }
    }
    #[inline]
    pub fn euid() -> u32 {
        unsafe { linux!(107, 175, 0, 0, 0, 0, 0, 0) as u32 }
    }
    #[inline]
    pub fn tid() -> i32 {
        unsafe { linux!(186, 178, 0, 0, 0, 0, 0, 0) as i32 }
    }
    #[inline]
    pub fn nofile_limit() -> Option<usize> {
        let mut lim = [0usize; 2];
        (unsafe { linux!(97, 163, 7, lim.as_mut_ptr(), 0, 0, 0, 0) } == 0).then_some(lim[0])
    }
    #[inline]
    pub fn vm_read(pid: i32, addr: u64, buf: &mut [u8]) -> bool {
        let n = buf.len();
        let [l, r] = [buf.as_mut_ptr() as usize, addr as usize].map(|b| [b, n]);
        unsafe { linux!(310, 270, pid, l.as_ptr(), 1, r.as_ptr(), 1, 0) == n as isize }
    }
    pub fn getrandom(buf: &mut [u8]) -> isize {
        unsafe { linux!(318, 278, buf.as_mut_ptr(), buf.len(), 0, 0, 0, 0) }
    }
    pub fn fcntl(fd: i32, cmd: usize, arg: isize) -> isize {
        // Restrict to scalar commands so callers cannot pass pointer-taking fcntl ops safely.
        return_if!(!matches!(cmd, 1030 | 1033 | 1034), -22);
        unsafe { linux!(72, 25, fd, cmd, arg, 0, 0, 0) }
    }
    pub fn pwrite(fd: i32, data: &[u8], off: usize) -> isize {
        unsafe { linux!(18, 68, fd, data.as_ptr(), data.len(), off, 0, 0) }
    }
    pub fn pidfd_send_signal(fd: i32, sig: i32) -> isize {
        unsafe { linux!(424, 424, fd, sig, 0, 0, 0, 0) }
    }
    pub fn ppoll(fd: i32, events: i16) -> isize {
        let mut p = [fd, i32::from(events)]; // struct pollfd { fd, events, revents: 0 }
        unsafe { linux!(271, 73, &raw mut p, 1, [0i64; 2].as_ptr(), 0, 0, 0) }
    }
    pub fn memfd_create(name: &CStr, flags: usize) -> Result<OwnedFd, i32> {
        let d = unsafe { linux!(319, 279, name.as_ptr(), flags, 0, 0, 0, 0) } as i32;
        unsafe { OwnedFd::from_raw(d) }.ok_or(d)
    }
    pub fn dup_cloexec(fd: i32) -> Result<OwnedFd, i32> {
        let d = fcntl(fd, 1030, 0) as i32; // F_DUPFD_CLOEXEC
        unsafe { OwnedFd::from_raw(d) }.ok_or(d)
    }

    /// Change protections without writing the host thread's errno.
    /// # Safety
    /// The caller owns the page-aligned range and must restore host permissions
    /// before giving up exclusive access to the code being patched.
    #[inline]
    pub unsafe fn mprotect(addr: Addr, len: usize, prot: i32) -> i32 {
        unsafe { linux!(10, 226, addr, len, prot, 0, 0, 0) as i32 }
    }

    type PhdrCb = unsafe extern "C" fn(&elf::Module, usize, Addr) -> i32;
    unsafe extern "C" {
        pub fn dlopen(path: Str, flags: i32) -> Addr;
        pub fn dlmopen(ns: isize, path: Str, flags: i32) -> Addr;
        pub fn dlsym(handle: Addr, name: Str) -> Addr;
        fn dlclose(handle: Addr) -> i32;
        pub fn getenv(name: Str) -> Str;
        pub fn realpath(path: Str, buf: &mut [u8; 4096]) -> Str;
        fn __errno_location() -> *mut core::cell::Cell<i32>;
        pub fn dladdr(addr: Addr, info: &mut elf::DlInfo) -> i32;
        pub fn dl_iterate_phdr(v: PhdrCb, data: Addr) -> i32;
        pub safe fn getpid() -> i32;
        pub safe fn getpagesize() -> i32;
        pub safe fn sysconf(name: i32) -> i64;
        pub fn raise(sig: i32) -> i32;
        pub fn sigaction(s: i32, a: *const core::ffi::c_void, o: *mut core::ffi::c_void) -> i32;
        #[cfg(target_arch = "aarch64")]
        fn __clear_cache(begin: usize, end: usize);
        #[cfg(target_arch = "riscv64")]
        fn __riscv_flush_icache(start: usize, end: usize, flags: usize) -> i32;
    }
    pub fn errno_slot() -> &'static core::cell::Cell<i32> {
        // SAFETY: libc always provides a valid thread-local errno slot.
        unsafe { &*__errno_location() }
    }
    pub fn errno() -> i32 {
        errno_slot().get()
    }
    /// # Safety
    /// `arg` must satisfy the kernel ABI for `req` (including valid pointee memory
    /// if `req` treats `arg` as a pointer).
    #[inline]
    pub unsafe fn ioctl_arg(fd: i32, req: usize, arg: usize) -> i32 {
        unsafe { linux!(16, 29, fd, req, arg, 0, 0, 0) as i32 }
    }
    /// # Safety
    /// `attr` must contain a valid `perf_event_attr` whose `size` field
    /// (zero meaning `PERF_ATTR_SIZE_VER0`, 64 bytes) fits within the slice.
    #[inline]
    pub unsafe fn perf_event_open(attr: &[u64], p: i32, c: i32, g: i32, f: usize) -> isize {
        return_if!(attr.is_empty(), -EINVAL as isize);
        let sz = (attr[0] >> 32) as usize;
        return_if!(
            if sz == 0 { 64 } else { sz } > size_of_val(attr),
            -EINVAL as isize
        );
        unsafe { linux!(298, 241, attr.as_ptr(), p, c, g, f, 0) }
    }
    /// RISC-V needs the Linux all-hart flush; generic `__clear_cache` can be a no-op.
    ///
    /// # Safety
    /// `[addr, addr + len)` must be a valid, mapped instruction range.
    #[inline]
    pub unsafe fn flush_icache(_a: usize, _n: usize) {
        #[cfg(any(target_arch = "aarch64", target_arch = "riscv64"))]
        if let Some(end) = _a.checked_add(_n) {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                __clear_cache(_a, end)
            };
            #[cfg(target_arch = "riscv64")]
            unsafe {
                __riscv_flush_icache(_a, end, 0)
            };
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
        pub fn open(path: &CStr, flags: i32) -> Option<Self> {
            let (p, f) = (path.as_ptr(), flags | O_CLOEXEC);
            unsafe { Self::from_raw(linux!(257, 56, -100isize, p, f, 0, 0, 0) as i32) }
        }
        pub fn entries(&self, mut visit: impl FnMut(&CStr)) {
            let mut buf = [0u8; 4096];
            while let n @ 1.. =
                unsafe { linux!(217, 61, self.0, buf.as_mut_ptr(), buf.len(), 0, 0, 0) }
            {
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
            read(self.0, buf)
        }
    }
    impl Drop for OwnedFd {
        fn drop(&mut self) {
            unsafe { linux!(3, 57, self.0, 0, 0, 0, 0, 0) };
        }
    }
    pub struct MappedRegion(*mut u8, usize);
    impl MappedRegion {
        /// # Safety
        /// Fixed mappings must not replace live storage. Page zero is a valid trampoline.
        pub unsafe fn map(addr: usize, len: usize, prot: i32, flags: i32, fd: i32) -> Option<Self> {
            unsafe { Self::try_map(addr, len, prot, flags, fd, 0) }.ok()
        }
        /// # Safety
        /// As for [Self::map], preserving the kernel error for retries.
        pub unsafe fn try_map(
            a: usize,
            n: usize,
            p: i32,
            m: i32,
            fd: i32,
            o: usize,
        ) -> Result<Self, i32> {
            let r = unsafe { linux!(9, 222, a, n, p, m, fd, o) };
            (r >= 0).then_some(Self(r as *mut u8, n)).ok_or(r as i32)
        }
        pub fn writable(n: usize) -> Result<Self, i32> {
            unsafe { Self::map(0, n, 3, 0x22, -1) }
                .filter(|m| !m.0.is_null())
                .ok_or(-ENOMEM)
        }
        pub fn as_ptr(&self) -> *mut u8 {
            self.0
        }
        pub fn leak(self) -> usize {
            core::mem::ManuallyDrop::new(self).0 as usize
        }
        /// # Safety
        /// Non-null `*ptr` with `*len` must come from `leak` and be reclaimed once.
        pub unsafe fn take(ptr: &mut Addr, len: &mut usize) -> Option<Self> {
            let p = core::mem::replace(ptr, core::ptr::null_mut());
            let n = core::mem::replace(len, 0);
            (!p.is_null()).then_some(Self(p.cast(), n))
        }
    }
    impl Drop for MappedRegion {
        fn drop(&mut self) {
            unsafe { linux!(11, 215, self.0, self.1, 0, 0, 0, 0) };
        }
    }
    pub fn with_file<T>(path: &CStr, flags: i32, visit: impl FnOnce(i32) -> T) -> Option<T> {
        OwnedFd::open(path, flags).map(|fd| visit(fd.as_raw()))
    }
    pub fn read(fd: i32, buf: &mut [u8]) -> usize {
        unsafe { linux!(0, 63, fd, buf.as_mut_ptr(), buf.len(), 0, 0, 0) }.max(0) as usize
    }
    /// Allocate a private zero-filled anonymous page-aligned buffer for the scope of `f`.
    pub fn with_anon<R>(len: usize, f: impl FnOnce(&mut [u8]) -> R) -> Result<R, i32> {
        let mem = MappedRegion::writable(len)?;
        // SAFETY: anonymous mmap is page-aligned, zero-filled, and exclusively owned here.
        Ok(f(unsafe {
            core::slice::from_raw_parts_mut(mem.as_ptr(), len)
        }))
    }
    /// Check shrink/grow/write seals before stat and map a sealed memfd read-only for `f`.
    pub fn with_sealed_map<R>(
        fd: &OwnedFd,
        max: usize,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Result<R, i32> {
        return_if!((fcntl(fd.as_raw(), 1034, 0) & 0x0f) != 0x0f, Err(-38)); // F_GET_SEALS
        let len = stat(fd.as_raw(), c"").ok_or(-38)?[6] as usize;
        return_if!(len == 0 || len > max, Err(-38));
        let mem = unsafe { MappedRegion::map(0, len, 1, 2, fd.as_raw()) }.ok_or(-12)?;
        // SAFETY: `fd` is sealed against shrink/grow/write before stat, so [0..len) is immutable.
        Ok(f(unsafe { core::slice::from_raw_parts(mem.as_ptr(), len) }))
    }
    // Most maps records fit in the stack window. Only long paths and map_files
    // resolution need a separate mapping.
    #[derive(Default)]
    pub struct LongPath(Option<MappedRegion>);
    impl LongPath {
        pub fn get(&mut self) -> Option<&mut Path> {
            self.0 = self
                .0
                .take()
                .or_else(|| MappedRegion::writable(size_of::<Path>()).ok());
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
            stat(OwnedFd::open(path, 0x200000)?.as_raw(), c"")
        } else {
            stat(-100, path)
        }?;
        Some(stat_id(&st))
    }
    pub fn stat_id(&[d, ino, ..]: &[u64; 18]) -> Id {
        let major = (d >> 8 & 0xfff) | (d >> 32 & 0xfffff000);
        [ino, major, (d & 0xff) | (d >> 12 & 0xffffff00)]
    }
    pub fn symbol(path: &CStr, base: usize, name: &CStr) -> Option<usize> {
        // The private view outlives the file but not its mapping.
        let fd = OwnedFd::open(path, 0)?;
        let len = stat(fd.as_raw(), c"")?[6] as usize;
        return_if!(!(64..=isize::MAX as usize).contains(&len), None);
        let map = unsafe { MappedRegion::map(0, len, 1, 2, fd.as_raw()) }?;
        drop(fd);
        let bytes = unsafe {
            core::slice::from_raw_parts(core::ptr::NonNull::new(map.as_ptr())?.as_ptr(), len)
        };
        let bias = if bytes.get(16) == Some(&2) { 0 } else { base };
        bias.checked_add(elf::lookup(bytes, name.to_bytes_with_nul(), false)?)
    }
    /// # Safety
    /// A non-null name must be a valid C string.
    #[cfg(feature = "uprobe")]
    pub unsafe extern "C" fn bpftime_uprobe_mapped(_: Addr, name: Str) -> bool {
        name.is_null() || uprobe::is_module_mapped(unsafe { CStr::from_ptr(name) })
    }
    /// # Safety
    /// Supply a valid C string and writable address slot.
    #[cfg(feature = "uprobe")]
    pub unsafe extern "C" fn bpftime_uprobe_parse(_: Addr, arg: Str, out: *mut Addr) -> i32 {
        return_if!(arg.is_null() || out.is_null(), -22);
        let arg = unsafe { CStr::from_ptr(arg) };
        let mut small = [0; 256];
        let mut large = LongPath::default();
        // A map_files name can expand to a full pathname.
        let result = if arg.count_bytes() < small.len() && !arg.to_bytes().starts_with(b"/proc/") {
            uprobe::target(arg, &mut small)
        } else {
            large.get().ok_or(-12).and_then(|p| uprobe::target(arg, p))
        };
        unsafe { *out = result.unwrap_or(0) as Addr };
        result.err().unwrap_or(0)
    }
    pub type Argv = *mut Str;
    pub type Main = unsafe extern "C" fn(i32, Argv, Argv) -> i32;
    pub type Start = unsafe extern "C" fn(Main, i32, Argv, Addr, Addr, Addr, Addr) -> i32;

    /// Resolve RTLD_NEXT in the interposing object. The server prepares before
    /// libc startup. The other libraries defer initialization until host main.
    #[macro_export]
    macro_rules! preload_main {
        ($lookup:path $(, before = $prepare:expr)? $(, main = $original:ident, $skip:expr, $init:expr)?) => {
            $(
                static $original: core::sync::atomic::AtomicPtr<core::ffi::c_void> = core::sync::atomic::AtomicPtr::new(core::ptr::null_mut());
                #[no_mangle]
                unsafe extern "C" fn bpftime_hooked_main(argc: i32, argv: $crate::linux::Argv, envp: $crate::linux::Argv) -> i32 {
                    $init;
                    let main: $crate::linux::Main = unsafe { core::mem::transmute($original.load(core::sync::atomic::Ordering::Acquire)) };
                    unsafe { main(argc, argv, envp) }
                }
            )?
            #[no_mangle]
            unsafe extern "C" fn __libc_start_main(
                main: $crate::linux::Main, argc: i32, argv: $crate::linux::Argv,
                init: $crate::Addr, fini: $crate::Addr, rtld_fini: $crate::Addr, stack: $crate::Addr,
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
