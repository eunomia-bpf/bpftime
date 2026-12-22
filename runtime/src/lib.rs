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
//! and the link-time panic handler below calls an undefined symbol on
//! purpose, so any reachable panic fails the link instead of pulling an
//! unwinding runtime or heap allocator into the static archive.

#![no_std]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
// A std consumer supplies the panic handler for both crate types.
#[cfg(any(feature = "std", panic = "unwind"))]
extern crate std;
#[cfg(not(any(test, feature = "std", panic = "unwind")))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}

// Short-circuit validation without evaluating the error path on success.
macro_rules! return_if {
    ($condition:expr) => {
        return_if!($condition, ())
    };
    ($condition:expr, $value:expr $(,)?) => {
        if $condition {
            return $value;
        }
    };
}

// A failed lookup at the ABI edge must return the caller's sentinel.
macro_rules! some_or_return {
    ($value:expr, $miss:expr $(,)?) => {
        match $value {
            Some(v) => v,
            None => return $miss,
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

// Only these records are shared with C. Keep private Rust layouts out of the header.
macro_rules! record {
    (ProgState { $($fields:tt)* }) => { record!(@emit pub ProgState { $($fields)* }); };
    (Handler { $($fields:tt)* }) => { record!(@emit pub Handler { $($fields)* }, Clone, Copy); };
    (@emit $vis:vis $name:ident { $($field:ident: $ty:ty),* $(,)? } $(, $derive:ident)*) => {
        #[repr(C)]
        #[derive($($derive),*)]
        pub struct $name { $($vis $field: $ty,)* }
    };
    ($($record:tt)*) => { record!(@emit pub(crate) $($record)*); };
}
mod attach;
mod config;
mod ffi;
mod handler;
mod logger;
pub(crate) mod map;
pub(crate) mod prog;
pub(crate) mod shm;
mod sys;

use core::ffi::{c_char, CStr};
use core::ptr::{null, null_mut};
pub use ffi::{bpftime_possible_cpus, ProgState};

#[cfg(target_os = "linux")]
pub fn lifecycle_ready(name: &[u8]) -> bool {
    let fd = sys::shm::lock(&shm::session::lock_path(name), true);
    sys::shm::unlock(fd);
    fd >= 0
}

pub type Handler = ffi::Handler;
pub type MapAttr = ffi::MapAttr;

macro_rules! map_fields {
    ($($field:ident: $ty:ty),*) => {
        impl MapAttr {
            pub fn from_fields(($($field,)*): ($($ty,)*)) -> Self {
                Self { $($field,)* }
            }
            $(pub fn $field(&self) -> $ty { self.$field })*
        }
    };
}
map_fields!(ty: i32, max_ents: u32, key_size: u32, value_size: u32, flags: u64,
    ifindex: u32, btf_vmlinux_value_type_id: u32, btf_id: u32, btf_key_type_id: u32,
    btf_value_type_id: u32, map_extra: u64, kernel_bpf_map_id: u32, gpu_thread_count: u64);

// The registry is process-global. Its lifetime is controlled by the caller.
macro_rules! registry {
    ($($name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr;)*) => {$(
        /// # Safety
        /// Serialize initialization and mutation. Keep the mapping and referenced
        /// entries live through use, including any returned pointers or borrows.
        /// Standalone programs must retain their name, owner and private
        /// instruction buffer from initialization through unload.
        pub unsafe fn $name($($args)*) $(-> $ret)? { $body }
    )*};
}
registry! {
    open(create: bool) -> bool => {
        ffi::bpftime_initialize_global_shm(if create { 3 } else { 1 });
        ffi::bpftime_global_shm_is_initialized()
    };
    remove() => ffi::bpftime_remove_global_shm();
    shm_name() -> *const c_char => ffi::shm_name();
    log(level: i32, msg: &str) => ffi::bpftime_log_emit(level, msg.as_ptr(), msg.len());
    capacity() -> i32 => shm::segment::table().len() as i32;
    next(start: i32) -> i32 => ffi::bpftime_next_live(start);
    handler(fd: i32) -> Option<Handler> => ffi::get(fd, 0).copied();
    handler_name(fd: i32) -> *const c_char => ffi::bpftime_handler_name(fd);
    instructions(fd: i32, count: &mut usize) -> *const u8 => ffi::bpftime_prog_insns(fd, count);
    create_map(fd: i32, name: &CStr, attr: MapAttr) -> i32 => ffi::bpftime_maps_create(fd, name.as_ptr(), attr);
    create_program(fd: i32, name: &CStr, ty: i32, data: &[u8]) -> i32 =>
        ffi::bpftime_progs_create(fd, data.as_ptr(), data.len() / 8, name.as_ptr(), ty);
    link(fd: i32, prog: i32, target: i32) -> i32 =>
        ffi::bpftime_link_create(fd, [prog, target, 0].as_mut_ptr().cast());
    software(fd: i32, cpu: i32, sample: i32, config: i64) -> i32 =>
        ffi::bpftime_add_software_perf_event_at(fd, cpu, sample, config);
    tracepoint(fd: i32, pid: i32, id: i32) -> i32 => ffi::bpftime_tracepoint_create(fd, pid, id);
    probe(fd: i32, pid: i32, name: &CStr, value: u64, ty: i32, aux: usize) -> i32 =>
        ffi::bpftime_rs_probe(null_mut(), fd, pid, name.as_ptr(), value, ty, aux);
    unpublish(fd: i32) => ffi::bpftime_unpublish(fd);
    close(fd: i32) => ffi::bpftime_close(fd);
    init(p: &mut ProgState) -> *const c_char => ffi::bpftime_init_standalone(p);
    load(p: &mut ProgState, vm: *const c_char) -> i32 => ffi::bpftime_rs_load(p, false, vm);
    load_aot(p: &mut ProgState, fd: i32) -> Option<i32> => {
        let (data, len) = ffi::object(ffi::get(fd, 3)?)?;
        Some(ffi::bpftime_rs_prog_aot(p, data, len))
    };
    exec(p: &ProgState, data: &mut [u8], out: &mut u64) -> i32 =>
        ffi::bpftime_rs_exec(p, data.as_mut_ptr().cast(), data.len(), out, false, null());
    unload(p: &mut ProgState) => { ffi::bpftime_rs_prog_unload(p, true); };
    enable(fd: i32, enabled: bool) => {
        if enabled { ffi::bpftime_perf_event_enable(fd) } else { ffi::bpftime_perf_event_disable(fd) };
    };
}

/// # Safety
/// Keep the mapping live until the iterator is dropped.
pub unsafe fn pids(server: bool) -> Option<impl Iterator<Item = i32>> {
    let h = shm::segment::header()?;
    let slots = if server { &h.servers } else { &h.clients };
    Some(
        slots
            .iter()
            .map(|s| s.load(core::sync::atomic::Ordering::Acquire))
            .filter(|&pid| pid > 0),
    )
}
