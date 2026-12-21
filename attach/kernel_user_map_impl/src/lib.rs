// SPDX-License-Identifier: MIT
//! Linux kernel-user map hooks. Only the fixed headers and inline values
//! live in the runtime slab. Descriptors and mappings are process-local.
#![no_std]

use core::ffi::{c_char, c_void};
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicI32, AtomicPtr, Ordering::*};

mod btf;
mod maps;
mod perf;

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}

type Ptr = *mut c_void;
type Key = *const u8;
const ARRAY: i32 = 1002;
const PERF: i32 = 1004;
const PERCPU: i32 = 1006;
const SLOTS: usize = 65536;
const EPERM: i32 = 1;
const ENOENT: i32 = 2;
const EINVAL: i32 = 22;
const ENOMEM: i32 = 12;

// By-value bpf_map_attr and the kernel hook table in runtime/src/ffi.rs.
#[repr(C)]
struct Attr {
    ty: i32,
    key_size: u32,
    size: u32,
    count: u32,
    flags: u64,
    ifindex: u32,
    btf: [u32; 4],
    extra: u64,
    id: i32,
    gpu_threads: u64,
}
#[repr(C)]
struct Hooks {
    size: unsafe extern "C" fn(Attr) -> usize,
    init: unsafe extern "C" fn(i32, Attr, Ptr),
    destroy: unsafe extern "C" fn(i32, Ptr),
    lookup: unsafe extern "C" fn(i32, Ptr, Key) -> *mut u8,
    update: unsafe extern "C" fn(i32, Ptr, Key, Key, u64) -> i64,
    delete: unsafe extern "C" fn(i32, Ptr, Key) -> i64,
    next: unsafe extern "C" fn(i32, Ptr, Key, *mut u8) -> i32,
    output: unsafe extern "C" fn(Ptr, Key, usize) -> i64,
    run: unsafe extern "C" fn(i32, Ptr, usize, *mut u64) -> i64,
    layout: unsafe extern "C" fn(*mut i64, *mut i64, *mut i64, *mut i64) -> bool,
    after_fork: unsafe extern "C" fn(),
}

#[cfg(not(test))]
#[used]
#[cfg_attr(target_os = "linux", link_section = ".init_array")]
static REGISTER: unsafe extern "C" fn() = bpftime_register_kernel_user_map_hooks;

#[no_mangle]
unsafe extern "C" fn bpftime_register_kernel_user_map_hooks() {
    extern "C" {
        fn bpftime_set_hooks(kind: i32, hooks: *const Hooks);
    }
    static HOOKS: Hooks = Hooks {
        size: maps::size,
        init: maps::init,
        destroy: maps::destroy,
        lookup: maps::lookup,
        update: maps::update,
        delete: maps::delete,
        next: maps::next,
        output: perf::output,
        run,
        layout: btf::layout,
        after_fork: maps::after_fork,
    };
    bpftime_set_hooks(1, &HOOKS);
}

extern "C" {
    fn close(fd: i32) -> i32;
    fn sysconf(name: i32) -> i64;
    fn __errno_location() -> *const i32;
    fn bpf_map_get_fd_by_id(id: i32) -> i32;
    fn bpf_obj_get_info_by_fd(fd: i32, info: *mut Info, size: *mut u32) -> i32;
    fn bpf_prog_test_run_opts(fd: i32, opts: *mut RunOpts) -> i32;
}

// Only request the fixed prefix of bpf_map_info.
#[repr(C)]
#[derive(Default)]
struct Info {
    ty: u32,
    id: i32,
    key_size: u32,
    size: u32,
    count: u32,
    flags: u32,
}
struct Fd(i32);
impl Drop for Fd {
    fn drop(&mut self) {
        unsafe {
            close(self.0);
        }
    }
}
impl Fd {
    fn new(fd: i32) -> Result<Self, i32> {
        if fd < 0 {
            Err(fd)
        } else {
            Ok(Self(fd))
        }
    }
    fn open(id: i32) -> Result<Self, i32> {
        Self::new(unsafe { bpf_map_get_fd_by_id(id) })
    }
    fn info(&self) -> Option<Info> {
        let mut info = Info::default();
        let mut len = size_of::<Info>() as u32;
        (unsafe { bpf_obj_get_info_by_fd(self.0, &mut info, &mut len) } == 0).then_some(info)
    }
    fn take(self) -> i32 {
        core::mem::ManuallyDrop::new(self).0
    }
}

#[repr(C)]
#[derive(Default)]
struct RunOpts {
    sz: usize,
    data_in: Ptr,
    data_out: Ptr,
    data_sizes: [u32; 2],
    ctx_in: Ptr,
    ctx_out: Ptr,
    ctx_size_in: u32,
    ctx_size_out: u32,
    retval: u32,
    repeat: i32,
    duration: u32,
    flags: u32,
    cpu: u32,
    batch_size: u32,
}
unsafe extern "C" fn run(fd: i32, ctx: Ptr, len: usize, out: *mut u64) -> i64 {
    let mut opts = RunOpts {
        sz: size_of::<RunOpts>(),
        ctx_in: ctx,
        ctx_size_in: len as u32,
        ..Default::default()
    };
    if bpf_prog_test_run_opts(fd, &mut opts) < 0 {
        return -i64::from(*__errno_location());
    }
    *out = opts.retval.into();
    0
}
