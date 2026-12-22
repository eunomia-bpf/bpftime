// SPDX-License-Identifier: MIT
extern crate bpftime_attach_base;
#[cfg(frida)] extern crate bpftime_frida;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{null, null_mut};
#[cfg(frida)]
use std::sync::atomic::Ordering::Relaxed;

type Ptr = *mut c_void;
type Str = *const c_char;
type Run = unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32;
include!("../../common/callback.rs");

use bpftime_runtime_rs::*;
extern "C" {
    #[cfg(any(frida, all(trap, llvm)))]
    fn dlsym(handle: Ptr, name: Str) -> Ptr;
    fn fork() -> i32;
    fn waitpid(pid: i32, status: *mut i32, flags: i32) -> i32;
    fn alarm(seconds: u32) -> u32;
    fn _exit(status: i32) -> !;
}

use bpftime_runtime_rs::helper_entries as helpers;

unsafe fn child(run: impl FnOnce()) {
    let pid = fork();
    assert!(pid >= 0);
    if pid == 0 {
        alarm(30);
        run();
        _exit(0);
    }
    let mut status = 0;
    assert_eq!(waitpid(pid, &mut status, 0), pid);
    assert_eq!(status, 0);
}

unsafe fn session(run: impl FnOnce(Ptr)) {
    let name = format!("attach-{}", std::process::id());
    std::env::set_var("BPFTIME_GLOBAL_SHM_NAME", &name);
    let name = CString::new(name).unwrap();
    bpftime_initialize_global_shm(4); // create only
    let ctx = bpftime_attach_ctx_create();
    assert!(!ctx.is_null());
    run(ctx);
    bpftime_ctx_destroy(ctx);
    bpftime_destroy_global_shm();
    assert!(bpftime_rs_shm_remove(name.as_ptr()));
}

unsafe fn link(event: i32, fd: i32) {
    assert_eq!(set_event_enabled(event,true), 0);
    assert_eq!(bpftime_rs_attach_link(fd, event, 0, null(), 0), fd);
}

unsafe fn scan(ctx: Ptr, expected: i32) {
    let mut failed = -1;
    assert_eq!(bpftime_attach_ctx_init_from_handlers(ctx, &mut failed), 0);
    assert_eq!(failed, expected);
}

#[cfg(frida)]
extern "C" {
    fn frida_init(m: Ptr, fuzzy: bool);
    fn frida_destroy(m: Ptr);
    fn frida_attach(
        m: Ptr,
        addr: Ptr,
        kind: i32,
        unified: bool,
        id: i32,
        run: Run,
        data: Ptr,
        destroy: Ptr,
    ) -> i32;
    fn frida_detach_id(m: Ptr, id: i32) -> i32;
    fn frida_detach_address(m: Ptr, addr: Ptr) -> i32;
    fn get_module_base_addr(module: Str) -> Ptr;
    #[cfg(not(target_os = "linux"))]
    fn find_function_addr_by_name(name: Str) -> Ptr;
}

#[cfg(all(frida, target_os = "linux"))]
unsafe extern "C" fn find_function_addr_by_name(name: Str) -> Ptr {
    // Match the static inline wrapper in uprobe.h on Linux.
    if name.is_null() {
        return null_mut();
    }
    let addr = dlsym(null_mut(), name); // RTLD_DEFAULT
    if addr.is_null() {
        bpftime_frida::bpftime_local_symbol(name)
    } else {
        addr
    }
}

#[cfg(frida)]
// Keep the opaque manager at a stable address through detach callbacks.
struct Hooks(Box<std::cell::UnsafeCell<[usize; 256]>>);

#[cfg(frida)]
impl Hooks {
    unsafe fn new(fuzzy: bool) -> Self {
        let m = Self(Box::new(std::cell::UnsafeCell::new([0; 256])));
        frida_init(m.ptr(), fuzzy);
        m
    }
    fn ptr(&self) -> Ptr {
        self.0.get().cast()
    }
    unsafe fn add(&self, addr: Ptr, kind: i32, id: i32, run: Run, data: Ptr) {
        assert_eq!(
            frida_attach(self.ptr(), addr, kind, true, id, run, data, null_mut()),
            id
        );
    }
    unsafe fn remove(&self, id: i32) {
        assert_eq!(frida_detach_id(self.ptr(), id), 0);
    }
}

#[cfg(frida)]
impl Drop for Hooks {
    fn drop(&mut self) {
        unsafe { frida_destroy(self.ptr()) }
    }
}
