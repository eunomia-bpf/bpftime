// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Attach-specific FFI glue. Core OS/syscall primitives live in `bpftime_runtime::sys::raw`.

use crate::{return_if, Addr, Str};
pub use bpftime_runtime::sys::raw::*;

pub type Helper = unsafe extern "C" fn(u64, u64, u64, u64, u64) -> u64;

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
mod attach_linux {
    use super::*;
    #[cfg(feature = "uprobe")]
    use crate::uprobe;
    #[cfg(feature = "uprobe")]
    use core::ffi::CStr;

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

    /// # Safety
    /// A non-null name must be a valid C string.
    #[cfg(feature = "uprobe")]
    pub unsafe extern "C" fn bpftime_uprobe_mapped(_: Addr, name: Str) -> bool {
        name.is_null() || uprobe::is_module_mapped(unsafe { CStr::from_ptr(name) })
    }

    #[cfg(feature = "uprobe")]
    fn parse_uprobe(arg: &CStr) -> Result<usize, i32> {
        let mut small = [0; 256];
        if arg.count_bytes() < small.len() && !arg.to_bytes().starts_with(b"/proc/") {
            return uprobe::target(arg, &mut small);
        }
        let mut large = LongPath::default();
        large.get().ok_or(-12).and_then(|p| uprobe::target(arg, p))
    }

    /// # Safety
    /// Supply a valid C string and writable address slot.
    #[cfg(feature = "uprobe")]
    pub unsafe extern "C" fn bpftime_uprobe_parse(_: Addr, arg: Str, out: *mut Addr) -> i32 {
        return_if!(arg.is_null() || out.is_null(), -22);
        let result = parse_uprobe(unsafe { CStr::from_ptr(arg) });
        unsafe { *out = result.unwrap_or(0) as Addr };
        result.err().unwrap_or(0)
    }

    pub type Argv = *mut Str;
    pub type Main = unsafe extern "C" fn(i32, Argv, Argv) -> i32;
    pub type Start = unsafe extern "C" fn(Main, i32, Argv, Addr, Addr, Addr, Addr) -> i32;

    /// Resolve RTLD_NEXT in the interposing object.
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
}
#[cfg(target_os = "linux")]
pub use attach_linux::*;
