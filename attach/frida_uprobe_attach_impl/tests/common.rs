// SPDX-License-Identifier: MIT

#[cfg(frida)]
use bpftime_frida::Manager;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{null, null_mut};
#[cfg(frida)]
use std::sync::atomic::Ordering::Relaxed;

type Ptr = *mut c_void;
type Str = *const c_char;

use bpftime_runtime::*;
extern "C" {
    #[cfg(any(frida, all(trap, llvm)))]
    fn dlsym(handle: Ptr, name: Str) -> Ptr;
    fn fork() -> i32;
    fn waitpid(pid: i32, status: *mut i32, flags: i32) -> i32;
    fn alarm(seconds: u32) -> u32;
    fn _exit(status: i32) -> !;
}

use bpftime_runtime::helper_entries as helpers;

unsafe fn child(run: impl FnOnce()) {
    let pid = unsafe { fork() };
    assert!(pid >= 0);
    if pid == 0 {
        unsafe { alarm(30) };
        run();
        unsafe { _exit(0) };
    }
    let mut status = 0;
    assert_eq!(unsafe { waitpid(pid, &mut status, 0) }, pid);
    assert_eq!(status, 0);
}

unsafe fn session(run: impl FnOnce(Ptr)) {
    let name = format!("attach-{}", std::process::id());
    std::env::set_var("BPFTIME_GLOBAL_SHM_NAME", &name);
    let name = CString::new(name).unwrap();
    unsafe { bpftime_initialize_global_shm(4) }; // create only
    let ctx = bpftime_attach_ctx_create();
    assert!(!ctx.is_null());
    run(ctx);
    unsafe { bpftime_ctx_destroy(ctx) };
    unsafe { bpftime_destroy_global_shm() };
    assert!(unsafe { bpftime_rs_shm_remove(name.as_ptr()) });
}

unsafe fn publish_program(name: &CStr, code: &[u64]) {
    let fd = unsafe { bpftime_progs_create(0, code.as_ptr().cast(), code.len(), name.as_ptr(), 0) };
    assert_eq!(fd, 0);
}

unsafe fn link(event: i32, fd: i32) {
    assert_eq!(unsafe { set_event_enabled(event, true) }, 0);
    assert_eq!(attach_link(fd, event, 0, None, 0), fd);
}

unsafe fn scan(ctx: Ptr, expected: i32) {
    let mut failed = -1;
    assert_eq!(
        unsafe { bpftime_attach_ctx_init_from_handlers(ctx, &mut failed) },
        0
    );
    assert_eq!(failed, expected);
}

#[cfg(all(frida, target_os = "linux"))]
extern "C" {
    fn get_module_base_addr(module: Str) -> Ptr;
}

#[cfg(all(frida, target_os = "linux"))]
unsafe fn find_function(name: &CStr) -> Ptr {
    let addr = unsafe { dlsym(null_mut(), name.as_ptr()) };
    if addr.is_null() {
        unsafe { bpftime_frida::bpftime_local_symbol(name.as_ptr()) }
    } else {
        addr
    }
}
