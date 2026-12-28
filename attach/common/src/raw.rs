// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]

#[cfg(target_os = "linux")]
mod linux_raw {
    use crate::{elf, Addr, Str};
    pub use bpftime_runtime::elf::symbol;
    pub use bpftime_runtime::linux::*;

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

    type PhdrCb = unsafe extern "C" fn(&elf::Module, usize, Addr) -> i32;
    unsafe extern "C" {
        pub fn dlopen(path: Str, flags: i32) -> Addr;
        pub fn dlmopen(ns: isize, path: Str, flags: i32) -> Addr;
        pub fn dlsym(handle: Addr, name: Str) -> Addr;
        fn dlclose(handle: Addr) -> i32;
        pub fn dladdr(addr: Addr, info: &mut elf::DlInfo) -> i32;
        pub fn dl_iterate_phdr(v: PhdrCb, data: Addr) -> i32;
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
    // Non-null handle keeps Option<DlHandle> pointer-sized.
    pub struct DlHandle(core::ptr::NonNull<core::ffi::c_void>);
    // SAFETY: The loader reference is process-wide and non-null. Only the loader
    // accesses the opaque pointer, and Drop releases the reference exactly once.
    unsafe impl Send for DlHandle {}
    unsafe impl Sync for DlHandle {}
    impl DlHandle {
        /// # Safety
        /// The library must be safe to initialize here and unload on any thread.
        pub unsafe fn open(path: &core::ffi::CStr, flags: i32) -> Option<Self> {
            core::ptr::NonNull::new(unsafe { dlopen(path.as_ptr(), flags) }).map(Self)
        }
        pub fn as_raw(&self) -> Addr {
            self.0.as_ptr()
        }
    }
    impl Drop for DlHandle {
        fn drop(&mut self) {
            unsafe { dlclose(self.0.as_ptr()) };
        }
    }

    pub type Argv = *mut Str;
    pub type Main = unsafe extern "C" fn(i32, Argv, Argv) -> i32;
    pub type Start = unsafe extern "C" fn(Option<Main>, i32, Argv, Addr, Addr, Addr, Addr) -> i32;

    /// Resolve RTLD_NEXT in the interposing object. The server prepares before
    /// libc startup. The other libraries defer initialization until host main.
    /// Nullable `Option<Main>` avoids null-fn UB if `bpftime_hooked_main` runs
    /// before `__libc_start_main` stores the entry point or if null is passed.
    #[macro_export]
    macro_rules! preload_main {
        ($lookup:path $(, before = $prepare:expr)? $(, main = $original:ident, $skip:expr, $init:expr)?) => {
            $(
                static $original: core::sync::atomic::AtomicPtr<core::ffi::c_void> =
                    core::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

                #[no_mangle]
                unsafe extern "C" fn bpftime_hooked_main(argc: i32, argv: $crate::raw::Argv, envp: $crate::raw::Argv) -> i32 {
                    let main: Option<$crate::raw::Main> = unsafe { core::mem::transmute($original.load(core::sync::atomic::Ordering::Acquire)) };
                    let main = $crate::some_or_return!(main, -1);
                    $init;
                    unsafe { main(argc, argv, envp) }
                }
            )?

            #[no_mangle]
            unsafe extern "C" fn __libc_start_main(
                main: Option<$crate::raw::Main>, argc: i32, argv: $crate::raw::Argv,
                init: $crate::Addr, fini: $crate::Addr, rtld_fini: $crate::Addr, stack: $crate::Addr,
            ) -> i32 {
                let symbol = unsafe { $lookup(usize::MAX as $crate::Addr, c"__libc_start_main".as_ptr()) };
                let start: Option<$crate::raw::Start> = unsafe { core::mem::transmute(symbol) };
                let start = $crate::some_or_return!(start, -1);
                $($prepare;)?
                $(
                    let main = main.map(|orig| {
                        $original.store(orig as $crate::Addr, core::sync::atomic::Ordering::Release);
                        let arg_ptr = if argc > 0 { unsafe { argv.as_ref() }.copied() } else { None };
                        let arg = arg_ptr.filter(|ptr| !ptr.is_null()).map(|ptr| unsafe { core::ffi::CStr::from_ptr(ptr) });
                        if $skip(arg) { orig } else { bpftime_hooked_main }
                    });
                )?
                unsafe { start(main, argc, argv, init, fini, rtld_fini, stack) }
            }
        };
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn page_zero_layout() {
        assert_eq!(size_of::<Option<DlHandle>>(), size_of::<Addr>());
        let mut page = [0; 4096];
        let jump = [0x50, 0x48, 0xb8, 1, 2, 3, 4, 5, 6, 7, 8, 0xff, 0xe0];
        unsafe { write_page(page.as_mut_ptr(), 512, &jump) };
        assert_eq!(&page[..512], &[0x90; 512]);
        assert_eq!(&page[512..525], &jump);
        assert_eq!(page[525], 0);
    }
}
#[cfg(target_os = "linux")]
pub use linux_raw::*;

#[cfg(feature = "uprobe")]
pub trait UprobeRead: Sized {
    fn read_uprobe(arg: Option<u32>) -> Option<u64>;
    const HELPERS: bpftime_runtime::HelperList = &[
        (183, c"bpf_get_func_arg", uprobe_helper::<Self, 183>),
        (184, c"bpf_get_func_ret_id", uprobe_helper::<Self, 184>),
        (186, c"bpf_get_retval", uprobe_helper::<Self, 186>),
    ];
}

#[cfg(feature = "uprobe")]
extern "C" fn uprobe_helper<Reader: UprobeRead, const ID: u32>(
    _: u64,
    arg0: u64,
    arg1: u64,
    _: u64,
    _: u64,
) -> u64 {
    use bpftime_runtime::sys::{EINVAL, ENOTSUP};
    let req = (ID == 183).then_some(arg0 as u32);
    let out = if ID == 183 { arg1 } else { arg0 };
    let invalid = ID == 183 || (ID == 184 && out == 0);
    let miss = if invalid { -EINVAL } else { -ENOTSUP };
    let value = crate::some_or_return!(Reader::read_uprobe(req), miss as u64);
    crate::return_if!(ID == 186, value);
    crate::return_if!(!bpftime_runtime::valid_buffer(out, 8), -EINVAL as u64);
    // SAFETY: `valid_buffer` verified a non-null 8-byte output range supplied by the eBPF caller.
    unsafe { (out as *mut u64).write_unaligned(value) };
    0
}
