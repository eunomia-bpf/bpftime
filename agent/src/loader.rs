// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;

unsafe extern "C" {
    pub(super) safe fn getpid() -> i32;
    pub(super) safe fn pthread_self() -> usize;
    pub(super) safe fn pthread_setcancelstate(mode: i32, previous: &mut i32) -> i32;
    #[cfg(not(test))]
    safe fn sched_yield() -> i32;
    fn setenv(key: Args, value: Args, overwrite: i32) -> i32;
    #[cfg(feature = "rocm")]
    fn bpftime_rocm_register(ctx: Ptr) -> i32;
    pub(super) fn dlsym(handle: Ptr, symbol: Args) -> Ptr;
    #[cfg(target_os = "linux")]
    static program_invocation_short_name: Args;
    #[cfg(target_os = "macos")]
    fn getprogname() -> Args;
}
pub(super) fn next(symbol: &CStr) -> Ptr {
    unsafe { dlsym(usize::MAX as Ptr, symbol.as_ptr()) }
}
pub(super) unsafe fn bytes<'a>(p: Args) -> &'a [u8] {
    return_if!(p.is_null(), &[]);
    unsafe { CStr::from_ptr(p) }.to_bytes()
}
pub(super) fn skip_agent(argv: Option<&CStr>) -> bool {
    let cfg = unsafe { &*agent_config() };
    let lists = [&cfg.allow_process, &cfg.deny_process];
    let [allow, deny] = lists.map(|s| unsafe { bytes(s.as_ptr()) });
    return_if!(cfg.invalid_process_filter, true);
    return_if!(allow.is_empty() && deny.is_empty(), false);
    #[cfg(target_os = "linux")]
    let fallback = unsafe { program_invocation_short_name };
    #[cfg(target_os = "macos")]
    let fallback = unsafe { getprogname() };
    let name = argv.map_or_else(|| unsafe { bytes(fallback) }, CStr::to_bytes);
    #[cfg(target_os = "linux")]
    return filtered(deny, allow, name, read_exe(&mut [0; 4096]));
    #[cfg(target_os = "macos")]
    filtered(deny, allow, name, &[])
}

fn filtered(deny: &[u8], allow: &[u8], argv: &[u8], exe: &[u8]) -> bool {
    let exe = exe.strip_suffix(b" (deleted)").unwrap_or(exe);
    let names = [argv, exe].map(|s| s.rsplit(|&b| b == b'/').next().unwrap_or_default());
    let matches = |list: &[u8]| {
        list.split(|&b| b == b',').any(|token| {
            let nonblank = |b: &u8| !matches!(b, b' ' | b'\t');
            let start = some_or_return!(token.iter().position(nonblank), false);
            let end = token.iter().rposition(nonblank).unwrap_or(start);
            names.contains(&&token[start..=end])
        })
    };
    matches(deny) || !allow.is_empty() && !matches(allow)
}

#[test]
fn process_filter() {
    let skip =
        |deny: &[u8], allow: &[u8]| filtered(deny, allow, b"/bin/sh", b"/bin/dash (deleted)");
    assert!(!skip(b"", b""));
    assert!(!skip(b"", b" sh , ,"));
    assert!(!skip(b"", b"bash,\tdash"));
    assert!(skip(b"dash", b"sh"));
    assert!(skip(b"sh", b"dash"));
    assert!(skip(b"", b"ash"));
}

pub(super) const CONTROL: &CStr = c"bpftime_agent_control";
type Control = unsafe extern "C" fn(Args);
use bpftime_attach_base::suppress_callbacks;
#[no_mangle]
pub(super) static bpftime_agent_injected: AtomicBool = AtomicBool::new(true);
#[cfg(not(test))]
#[used]
#[cfg_attr(target_os = "linux", link_section = ".fini_array")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_term_func")]
static FINI: extern "C" fn() = fini;
#[cfg(not(test))]
extern "C" fn fini() {
    return_if!(STATE.load(Acquire) == IDLE);
    let pid = getpid();
    if child(pid) {
        // Never wait on an inherited updater or tear down parent backends.
        return_if!(ACTIVE.swap(0, AcqRel) != pid);
    } else {
        let clock = || clock(if cfg!(target_os = "macos") { 6 } else { 1 });
        let start = clock();
        let wait = || clock().wrapping_sub(start) < 1_000_000_000 && sched_yield() == 0;
        let drained = exit(pthread_self(), || start != 0 && wait());
        STATE.store(EXITING, Release);
        #[cfg(target_os = "linux")]
        stop_agent_ipc();
        ACTIVE.store(0, Release);
        unsafe { bpftime_attach_base::process_attach_callbacks_suppressed.store(true, Release) };
        return_if!(!drained);
        #[cfg(target_os = "linux")]
        bpftime_trace_end();
        return_if!(CTX.load(Acquire).is_null());
    }
    leave_shm(pid, false);
}

fn values<'a>(args: &'a [u8], key: &'static [u8]) -> impl Iterator<Item = &'a [u8]> {
    args.split(|b| matches!(b, b';' | b' ' | b'\t'))
        .filter_map(|s| s.strip_prefix(key))
}
#[cfg(feature = "cuda")]
#[inline(never)]
fn set(args: &[u8], key: &'static [u8], name: &CStr) {
    let mut buf = [0u8; 4096];
    for v in values(args, key).filter(|v| v.len() < 4096) {
        buf[..v.len()].copy_from_slice(v);
        buf[v.len()] = 0;
        unsafe { setenv(name.as_ptr(), buf.as_ptr().cast(), 1) };
    }
}
pub(super) fn update_session(data: Option<&[u8]>) -> i32 {
    return_if!(child(getpid()), INVALID);
    let apply = || data.map_or_else(|| detach(CTX.load(Acquire)), refresh);
    run(pthread_self(), apply)
}
fn refresh(_data: &[u8]) -> i32 {
    with_shm_lock(|| unsafe {
        let ctx = CTX.load(Acquire);
        if let Some(Err(rc)) = ctx.is_null().then(|| open_shm()) {
            return rc;
        }
        #[cfg(feature = "cuda")]
        {
            set(_data, b"cuda_late_ptx_dir=", c"BPFTIME_CUDA_LATE_PTX_DIR");
            let key = b"cuda_disable_cuobjdump=";
            set(_data, key, c"BPFTIME_CUDA_DISABLE_CUOBJDUMP");
        }
        // The last registered backend distinguishes a pinned partial setup.
        if !ctx.is_null() && (!cfg!(target_os = "linux") || !bpftime_backend(ctx, 2).is_null()) {
            let rc = detach(ctx);
            return if rc == 0 { arm(ctx) } else { rc };
        }
        let rc = bpftime_attach_ctx_destroy(ctx);
        return_if!(rc < 0, rc);
        let ctx = bpftime_attach_ctx_create();
        CTX.store(ctx, Release);
        return_if!(!ctx.is_null() && initialize(ctx).is_some(), 0);
        // Busy callbacks pin both the mapping and the context for a retry.
        let rc = bpftime_attach_ctx_destroy(ctx);
        return_if!(rc < 0, rc);
        CTX.store(null_mut(), Release);
        bpftime_destroy_global_shm();
        INVALID
    })
}
unsafe fn initialize(ctx: Ptr) -> Option<()> {
    // Registration and initial arming share exclusive access to the new context.
    unsafe {
        #[cfg(feature = "bpftime_frida")]
        (bpftime_frida::register(ctx) >= 0).then_some(())?;
        #[cfg(feature = "bpftime_inline_hook")]
        (bpftime_inline_hook::register(ctx) >= 0).then_some(())?;
        #[cfg(feature = "bpftime_trap")]
        (bpftime_trap::register(ctx) >= 0).then_some(())?;
        #[cfg(feature = "cuda")]
        core::ptr::NonNull::new(bpftime_nv_attach_impl::bpftime_cuda_factory(ctx))?;
        #[cfg(feature = "rocm")]
        (bpftime_rocm_register(ctx) >= 0).then_some(())?;
        #[cfg(target_os = "linux")]
        (bpftime_trace_register(ctx) >= 0).then_some(())?;
        (arm(ctx) == 0).then_some(())
    }
}
unsafe fn arm(ctx: Ptr) -> i32 {
    unsafe {
        let (old, mut failed) = (suppress_callbacks(true), 0);
        let rc = bpftime_attach_ctx_init_from_handlers(ctx, &mut failed);
        suppress_callbacks(old);
        let pid = getpid();
        if rc < 0 || !bpftime_agent_pid(pid, true) {
            bpftime_attach_ctx_destroy_all(ctx);
            return if rc < 0 { rc } else { -11 };
        }
        ACTIVE.store(pid, Release);
        if failed == 0 {
            log_emit(2, b"Attach successfully");
        } else {
            let mut buf = [0; 80];
            let suffix = " handler(s) not instantiated";
            let msg = message(&mut buf, "Attach finished with ", failed, suffix);
            log_emit(3, msg);
        }
        // Negative until first publication. A shared PID slot can survive execve.
        if OWNER.swap(pid, AcqRel) < 0 {
            #[cfg(target_os = "linux")]
            bpftime_trace_start();
            setenv(c"BPFTIME_USED".as_ptr(), c"1".as_ptr(), 0);
        }
        0
    }
}
#[no_mangle]
pub(super) unsafe extern "C" fn bpftime_agent_control(data: Args) {
    bpftime_agent_injected.store(true, Release);
    let args = unsafe { bytes(data) };
    let rc = update_session(Some(args));
    return_if!(!matches!(rc, 0 | BUSY));
    #[cfg(target_os = "linux")]
    {
        start_agent_ipc();
        return_if!(rc == 0);
        forward_refresh(args);
    }
}
#[no_mangle]
unsafe extern "C" fn bpftime_agent_main(data: Args, resident: &mut i32) {
    bpftime_agent_injected.store(true, Release);
    *resident = unsafe { start_agent(data) }.into();
}

// The loader supplies a nullable, NUL-terminated argument and a writable
// residency flag. Only the winning initializer may publish a context.
unsafe fn start_agent(data: Args) -> bool {
    return_if!(child(getpid()) || skip_agent(None), false);
    let args = unsafe { bytes(data) };
    #[cfg(target_os = "linux")]
    return_if!(forward_refresh(args), false);
    let other = next(CONTROL);
    #[cfg(target_os = "linux")]
    let other = if other.is_null() { resident() } else { other };
    if !other.is_null() && other != bpftime_agent_control as Ptr {
        unsafe { core::mem::transmute::<Ptr, Control>(other)(data) };
        return false;
    }
    let rc = run(STARTING, || {
        let rc = refresh(args);
        // A failed teardown pins the library. A co-preloaded server can create SHM later.
        let pinned = rc == 0 || !CTX.load(Acquire).is_null();
        #[cfg(target_os = "linux")]
        if pinned || rc == -linux::ENOENT && !bpftime_agent_injected.load(Acquire) {
            return_if!(start_agent_ipc(), 0);
        }
        return_if!(pinned, 0);
        INVALID
    });
    return_if!(rc != BUSY, rc == 0);
    #[cfg(target_os = "linux")]
    start_agent_ipc();
    let force = values(args, b"force_reinit=").next();
    if matches!(force, Some(b"1" | b"true" | b"yes")) {
        unsafe { bpftime_agent_control(data) };
    }
    true
}

// Linux waits for the hooked main, after the VM factories have registered.
#[cfg(all(target_os = "macos", not(test)))]
#[used]
#[link_section = "__DATA,__mod_init_func"]
static INIT: extern "C" fn() = start_preload;
#[cfg(not(test))]
pub(super) extern "C" fn start_preload() {
    // The Darwin initializer can run before the runtime snapshots the environment.
    #[cfg(target_os = "macos")]
    unsafe {
        let cfg = agent_config();
        bootstrap(&mut *cfg.cast_mut());
        return_if!(skip_agent(None) || bpftime_rs_shm_status((*cfg).global_shm_name.as_ptr()) != 0);
    }
    bpftime_agent_injected.store(false, Release);
    unsafe { start_agent(c"".as_ptr()) };
}
#[cfg(target_os = "linux")]
#[no_mangle]
extern "C" fn _bpftime__setup_syscall_trace_callback(hook: Option<&mut syscall_ffi::Hook>) {
    if let Some(hook) = hook.filter(|_| !skip_agent(None)) {
        install_syscall_hook(hook);
        unsafe { start_agent(c"".as_ptr()) };
    }
}
#[cfg(feature = "cuda")]
#[no_mangle]
unsafe extern "C" fn __cudaRegisterFatBinary(fatbin: Ptr) -> Ptr {
    let orig = next(c"__cudaRegisterFatBinary");
    return_if!(orig.is_null(), null_mut());
    unsafe { core::mem::transmute::<Ptr, unsafe extern "C" fn(Ptr) -> Ptr>(orig)(fatbin) }
}
#[cfg(all(feature = "rocm", not(test)))]
#[no_mangle]
unsafe extern "C" fn rocprofiler_configure(version: u32, _: Args, _: u32, client: Ptr) -> Ptr {
    type Init = extern "C" fn() -> bool;
    extern "C" {
        fn configure_rocm_profiler(v: u32, client: Ptr, init: Init, fini: extern "C" fn()) -> Ptr;
    }
    extern "C" fn init() -> bool {
        if STATE.load(Acquire) == IDLE {
            start_preload()
        }
        !matches!(STATE.load(Acquire), IDLE | STARTING | EXITING)
    }
    extern "C" fn fini() {
        update_session(None);
    }
    let enabled = env(c"BPFTIME_ROCM_ATTACH", |v| v == Some(b"1"));
    return_if!(!enabled, null_mut());
    unsafe { configure_rocm_profiler(version, client, init, fini) }
}
