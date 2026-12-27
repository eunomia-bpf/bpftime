/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Panic-free, dependency-free `no_std` core of the bpftime runtime.
//!
//! Every module operates on raw pointers into preallocated flat shared
//! memory: no `alloc`, no `&[u8]`/`&mut [u8]` over cross-process memory, no
//! panicking arithmetic or indexing. The crate profiles set `panic = "abort"`
//! and the shared link-time panic handler calls an undefined symbol on
//! purpose, so any reachable panic fails the link instead of pulling an
//! unwinding runtime or heap allocator into the static archive.
//!
//! # Safety
//! For unsafe operations, keep the shared session mapped and the referenced
//! handles live. Pointers must cover the specified sizes, strings must be
//! terminated, and output buffers must be writable. Registered callbacks and
//! their contexts must remain valid until deregistration and quiescence.

#![no_std]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]

// Short-circuit validation without evaluating the error path on success.
#[doc(hidden)]
#[macro_export]
macro_rules! return_if {
    ($condition:expr $(, $value:expr)? $(,)?) => {
        if $condition {
            return $($value)?;
        }
    };
}

// A failed lookup at the ABI edge returns the caller's sentinel, or
// returns directly from a void callback.
#[doc(hidden)]
#[macro_export]
macro_rules! some_or_return {
    ($value:expr $(, $miss:expr)? $(,)?) => {
        match $value {
            Some(v) => v,
            None => return $($miss)?,
        }
    };
}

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

// Target Linux syscall dispatch using build.rs-probed numbers from sys::abi.
#[cfg(target_os = "linux")]
#[macro_export]
macro_rules! sys {
    ($n:ident $(,$a:expr)*) => {{
        let a = [$($a as usize,)* 0, 0, 0, 0, 0, 0];
        $crate::sys::raw($crate::sys::abi::$n as usize, [a[0], a[1], a[2], a[3], a[4], a[5]])
    }};
}

// Preserve the negative status when a fallible operation reaches an ABI callback.
#[macro_export]
macro_rules! status {
    ($result:expr) => {
        match $result {
            Ok(v) => v,
            Err(code) => return code as _,
        }
    };
}

// Single-expression C entry points share the same export attributes.
// The header generator reads each signature directly from the invocation.
macro_rules! export {
    (unsafe fn $($rest:tt)*) => { export!(@emit [unsafe] $($rest)*); };
    (fn $($rest:tt)*) => { export!(@emit [] $($rest)*); };
    (@emit [$($s:tt)*] $name:ident($($arg:tt)*) $(-> $ret:ty)? => $body:expr) => {
        #[no_mangle]
        pub $($s)* extern "C" fn $name($($arg)*) $(-> $ret)? { $body }
    };
}

// The header generator selects the records used by native callers.
macro_rules! record {
    ($name:ident { $($field:ident: $ty:ty = $default:expr),+ $(,)? }) => {
        record!($name { $($field: $ty),+ });
        impl Default for $name {
            fn default() -> Self { Self { $($field: $default),+ } }
        }
    };
    ($name:ident { $($field:ident: $ty:ty),* $(,)? } $(, $derive:ident)*) => {
        #[repr(C)]
        #[derive($($derive),*)]
        pub struct $name { $(pub $field: $ty,)* }
    };
}
// Run each case in its fixture. Keep a distinct test entry point so the
// child process can select it by name, including for parallel test runs.
#[cfg(test)]
macro_rules! fixture {
    ($setup:ident, $name:ident, $body:expr) => {
        #[test]
        fn $name() {
            $setup($body)
        }
    };
}

#[allow(clippy::missing_safety_doc, reason = "See crate safety contract")]
mod attach;
pub mod btf;
pub use btf::TaskStruct;
mod config;
pub mod elf;
#[allow(
    clippy::missing_safety_doc,
    unsafe_code,
    reason = "See crate safety contract"
)]
mod ffi;
#[allow(clippy::missing_safety_doc, reason = "See crate safety contract")]
mod handler;
#[allow(clippy::missing_safety_doc, reason = "See crate safety contract")]
mod helper;
mod logger;
mod map;
pub mod maps;
#[allow(clippy::missing_safety_doc, reason = "See crate safety contract")]
mod prog;
mod shm;
pub mod sys;

pub use attach::owner::*;
pub use config::{apply as apply_config, bootstrap, BootstrapConfig, RuntimeConfig};
pub use ffi::*;
pub use handler::{ring::*, storage::*, table::*};
pub use helper::adapters::*;
#[cfg(target_os = "linux")]
pub use helper::iter::{publish_prog, verify_iter, visit_clients, IterProg, Seq, CAP};
pub(crate) use logger::log_named;
pub use logger::{level as log_threshold, log_level, LogRecord, LogRing, LOG_LEVELS};
pub use map::dispatch::{
    is_gpu as map_is_gpu, ARRAY as ARRAY_MAP, GPU_KERNEL_SHARED_ARRAY_MAP, PROG_ARRAY, RINGBUF,
};
pub use map::hash::{hash_bytes, next_prime as hash_next_prime};
pub use map::MapAttr;
pub use prog::{tail::drop_targets, vm::*};
pub use shm::{
    async_ring::*,
    lock::{bpftime_shm_lock_try_acquire, bpftime_shm_lock_trylock_skips},
    segment::{created as bpftime_created, state_mapping},
    session::{rules as async_rules, *},
};
#[cfg(target_os = "linux")]
pub use sys::linux;
pub use sys::lock::{init_once, lock, try_with, wait_while, wake, Bss};
pub use sys::platform::{
    bpftime_possible_cpus, bpftime_vcpu_slot_count, my_sched_getcpu, tls as execution_tls,
};
pub use sys::task::tls as helper_tls;
pub use sys::task::{
    bpftime_callback_state, set_override, suppress_callbacks, with_callback, with_callback_context,
    with_override, Callbacks, PerfSample, ThreadState, ZERO_STACK,
};
pub use sys::{errno_slot, host_errno, process_attach_callbacks_suppressed};

use core::ffi::{c_char, c_void, CStr};
use core::ptr::null_mut;
use core::sync::atomic::Ordering::Release;
use map::MapPlan;
use shm::hash::BloomFilter;
#[cfg(test)]
use shm::perf::PerfRing;
pub use shm::segment::Slab;
use sys::{
    os::local_pid,
    task::{tls, PROCESS},
};
pub type Addr = *mut c_void;
pub type Str = *const c_char;
pub type Path = [u8; 4096];
type Ptr = Addr;
type Name = Str;

// The loader and VM must agree on which programs bypass host compilation.
pub fn device_program(n: &[u8], cuda: bool, rocm: bool) -> (bool, bool) {
    (
        cuda && n.starts_with(b"cuda__"),
        rocm && n.ends_with(b"__rocm"),
    )
}
pub const INVALID: i32 = -sys::EINVAL as i32;
const MISSING: i32 = -sys::ENOENT as i32;
// Consume each value before the next getenv. As in C, callers must keep
// the environment stable during startup/reload.
#[allow(unsafe_code)]
pub fn env<T>(key: &CStr, read: impl FnOnce(Option<&[u8]>) -> T) -> T {
    let p = unsafe { sys::os::getenv(key.as_ptr()) };
    read((!p.is_null()).then(|| unsafe { CStr::from_ptr(p).to_bytes() }))
}
#[allow(unsafe_code)]
pub(crate) unsafe fn name_bytes<'a>(p: Name) -> &'a [u8] {
    return_if!(p.is_null(), &[]);
    unsafe { CStr::from_ptr(p) }.to_bytes()
}
#[cfg(not(test))]
#[used]
#[cfg_attr(target_os = "linux", link_section = ".init_array.00101")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_init_func")]
#[allow(unsafe_code)]
static START: unsafe extern "C" fn() = startup;
#[allow(unsafe_code)]
unsafe extern "C" fn startup() {
    extern "C" {
        fn pthread_atfork(a: extern "C" fn(), b: extern "C" fn(), c: unsafe extern "C" fn())
            -> i32;
    }
    #[cfg(target_os = "linux")]
    for (slot, addr) in sys::os::VDSO.iter().zip(sys::linux::vdso()) {
        slot.store(addr, Release);
    }
    unsafe { defaults() };
    let rc = unsafe { pthread_atfork(before_fork, parent_fork, after_fork) };
    PROCESS.fork_ready.store(rc == 0, Release);
}

#[cfg(test)]
#[path = "tests/runtime.rs"]
pub(crate) mod tests;
