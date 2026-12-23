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

use bpftime_runtime::{KernelHooks as Hooks, MapAttr as Attr};
#[cfg(not(test))]
#[used]
#[cfg_attr(target_os = "linux", link_section = ".init_array")]
static REGISTER: extern "C" fn() = register;

pub extern "C" fn register() {
    static HOOKS: Hooks = Hooks {
        size: maps::size,
        init: maps::init,
        drop: maps::destroy,
        lookup: maps::lookup,
        update: maps::update,
        delete: maps::delete,
        next: maps::next,
        output: perf::output,
        run,
        after_fork: maps::after_fork,
    };
    bpftime_runtime::install_kernel_hooks(&HOOKS);
}

unsafe extern "C" {
    fn close(fd: i32) -> i32;
    safe fn getpid() -> i32;
    safe fn sysconf(name: i32) -> i64;
    fn __errno_location() -> *const i32;
    #[cfg(not(test))]
    safe fn bpf_map_get_fd_by_id(id: u32) -> i32;
    fn bpf_obj_get_info_by_fd(fd: i32, info: &mut Info, size: &mut u32) -> i32;
    fn bpf_prog_test_run_opts(fd: i32, opts: &mut RunOpts) -> i32;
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
    #[forbid(unsafe_code)]
    fn new(fd: i32) -> Result<Self, i32> {
        (fd >= 0).then(|| Self(fd)).ok_or(fd)
    }
    #[cfg(not(test))]
    fn open(id: i32) -> Result<Self, i32> {
        Self::new(bpf_map_get_fd_by_id(id as u32))
    }
    fn info(&self) -> Option<Info> {
        #[cfg(test)]
        if let Some(info) = maps::tests::stand_in(self.0) {
            return Some(info);
        }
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
    // repeat, duration, flags, cpu, batch_size
    unused: [u32; 5],
}
fn errno() -> i32 {
    // Read the calling thread's error before releasing any descriptors.
    unsafe { *__errno_location() }
}
unsafe fn run(fd: i32, ctx: Ptr, len: usize, out: *mut u64) -> i64 {
    let mut opts = RunOpts {
        sz: size_of::<RunOpts>(),
        ctx_in: ctx,
        ctx_size_in: len as u32,
        ..Default::default()
    };
    if bpf_prog_test_run_opts(fd, &mut opts) < 0 {
        return -i64::from(errno());
    }
    *out = opts.retval.into();
    0
}
