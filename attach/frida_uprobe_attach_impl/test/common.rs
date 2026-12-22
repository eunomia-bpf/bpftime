// SPDX-License-Identifier: MIT
extern crate bpftime_attach_base;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{null, null_mut};
#[cfg(frida)]
use std::sync::atomic::Ordering::Relaxed;

type Ptr = *mut c_void;
type Str = *const c_char;
type Run = unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32;
include!("../../common/callback.rs");

#[repr(C)]
struct Helper {
    id: u32,
    name: Str,
    func: Ptr,
}
extern "C" {
    fn bpftime_rs_helpers(group: u32, n: *mut usize) -> *const Helper;
    fn bpftime_initialize_global_shm(mode: i32);
    fn bpftime_destroy_global_shm();
    fn bpftime_rs_shm_remove(name: Str) -> bool;
    fn bpftime_attach_ctx_create() -> Ptr;
    fn bpftime_ctx_destroy(ctx: Ptr);
    fn bpftime_attach_ctx_init_from_handlers(ctx: Ptr, failed: *mut i32) -> i32;
    #[cfg(any(frida, all(trap, llvm)))]
    fn dlsym(handle: Ptr, name: Str) -> Ptr;
    #[cfg(any(frida, trap))]
    fn bpftime_ctx_run(ctx: Ptr, action: i32, fd: i32) -> i32;
    fn bpftime_program(ctx: Ptr, fd: i32) -> Ptr;
    fn bpftime_progs_create(fd: i32, code: *const u64, n: usize, name: Str, ty: i32) -> i32;
    #[cfg(frida)]
    fn bpftime_uprobe_create(
        fd: i32,
        pid: i32,
        name: Str,
        off: usize,
        ret: bool,
        ref_ctr: usize,
    ) -> i32;
    fn bpftime_perf_event_enable(fd: i32) -> i32;
    fn bpftime_rs_attach_link(
        fd: i32,
        event: i32,
        prog: i32,
        cookie: *const u64,
        owner: i32,
    ) -> i32;
    #[cfg(frida)]
    fn bpftime_close(fd: i32);
    fn fork() -> i32;
    fn waitpid(pid: i32, status: *mut i32, flags: i32) -> i32;
    fn alarm(seconds: u32) -> u32;
    fn _exit(status: i32) -> !;
}

unsafe fn helpers(group: u32) -> &'static [Helper] {
    let mut n = 0;
    std::slice::from_raw_parts(bpftime_rs_helpers(group, &mut n), n)
}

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
    assert_eq!(bpftime_perf_event_enable(event), 0);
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
    extern "C" {
        fn bpftime_local_symbol(name: Str) -> Ptr;
    }
    // Match the static inline wrapper in uprobe.h on Linux.
    if name.is_null() {
        return null_mut();
    }
    let addr = dlsym(null_mut(), name); // RTLD_DEFAULT
    if addr.is_null() {
        bpftime_local_symbol(name)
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
