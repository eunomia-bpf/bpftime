// SPDX-License-Identifier: MIT
//! Linux kernel-user map hooks. Only the fixed headers and inline values
//! live in the runtime slab. Descriptors and mappings are process-local.
#![no_std]

use bpftime_runtime::return_if;
use core::ffi::{c_char, c_void};
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicI32, AtomicPtr, Ordering::*};

#[allow(unsafe_code)]
mod btf;
#[allow(unsafe_code)]
mod maps;
#[allow(unsafe_code)]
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
#[allow(unsafe_code)]
static REGISTER: extern "C" fn() = register;

pub extern "C" fn register() {
    bpftime_runtime::install_kernel_hooks(&maps::HOOKS);
}

#[allow(unsafe_code)]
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
#[allow(unsafe_code)]
impl Drop for Fd {
    fn drop(&mut self) {
        unsafe {
            close(self.0);
        }
    }
}
#[allow(unsafe_code)]
impl Fd {
    fn new(fd: i32) -> Result<Self, i32> {
        (fd >= 0).then(|| Self(fd)).ok_or(fd)
    }
    #[cfg(not(test))]
    fn open(id: i32) -> Result<Self, i32> {
        Self::new(bpf_map_get_fd_by_id(id as u32))
    }
    fn info(&self) -> Option<Info> {
        Self::query(self.0)
    }
    // A cached number can have been reassigned to a host descriptor.
    fn query(fd: i32) -> Option<Info> {
        #[cfg(test)]
        if let Some(info) = maps::tests::stand_in(fd) {
            return Some(info);
        }
        let mut info = Info::default();
        let mut len = size_of::<Info>() as u32;
        (unsafe { bpf_obj_get_info_by_fd(fd, &mut info, &mut len) } == 0).then_some(info)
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
#[allow(unsafe_code)]
fn errno() -> i32 {
    // Read the calling thread's error before releasing any descriptors.
    unsafe { *__errno_location() }
}
#[allow(unsafe_code)]
unsafe fn run(fd: i32, ctx: Ptr, len: usize, out: *mut u64) -> i64 {
    let mut opts = RunOpts {
        sz: size_of::<RunOpts>(),
        ctx_in: ctx,
        ctx_size_in: len as u32,
        ..Default::default()
    };
    return_if!(
        unsafe { bpf_prog_test_run_opts(fd, &mut opts) } < 0,
        -i64::from(errno())
    );
    unsafe { *out = opts.retval.into() };
    0
}
