// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;

unsafe extern "C" {
    pub(super) safe fn getpid() -> i32;
    pub(super) safe fn pthread_self() -> usize;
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
    let [allow, deny] =
        [cfg.allow_process.as_ptr(), cfg.deny_process.as_ptr()].map(|p| unsafe { bytes(p) });
    return_if!(cfg.invalid_process_filter, true);
    return_if!(allow.is_empty() && deny.is_empty(), false);
    #[cfg(target_os = "linux")]
    let default = || unsafe { bytes(program_invocation_short_name) };
    #[cfg(target_os = "macos")]
    let default = || unsafe { bytes(getprogname()) };
    let name = argv.map_or_else(default, CStr::to_bytes);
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
pub(super) fn resident_control() -> Option<Control> {
    let other = |p: Ptr| !p.is_null() && p != bpftime_agent_control as Ptr;
    let control = next(CONTROL);
    #[cfg(target_os = "linux")]
    let control = if other(control) { control } else { resident() };
    // Only the matching control symbol from another loaded object is callable.
    other(control).then(|| unsafe { core::mem::transmute::<Ptr, Control>(control) })
}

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
    #[cfg(target_os = "linux")]
    stop_agent_ipc();
    let pid = getpid();
    return_if!(state() == IDLE);
    if child(pid) {
        // Never wait on an inherited updater or tear down parent backends.
        return_if!(ACTIVE.swap(0, AcqRel) != pid);
    } else {
        let clock = || clock(if cfg!(target_os = "macos") { 6 } else { 1 });
        let start = clock();
        let wait = || {
            return_if!(
                start == 0 || clock().wrapping_sub(start) >= 1_000_000_000,
                false
            );
            sched_yield();
            true
        };
        return_if!(!exit(pthread_self(), wait));
        ACTIVE.store(0, Release);
        unsafe { bpftime_attach_base::process_attach_callbacks_suppressed.store(true, Release) };
        #[cfg(target_os = "linux")]
        bpftime_trace_end();
        return_if!(CTX.load(Acquire).is_null());
    }
    if bpftime_global_shm_is_initialized() {
        leave_shm(pid, false);
    }
}

pub(super) fn refresh(data: &[u8]) -> i32 {
    let mut ctx = CTX.load(Acquire);
    let rc = with_shm_lock(|| unsafe {
        if ctx.is_null() {
            if let Err(rc) = open_shm() {
                return rc;
            }
        }
        options(data, true);
        // Trace registration is last. Retire a partially registered
        // context instead of starting an uninitialized trace.
        if !ctx.is_null() && (!cfg!(target_os = "linux") || !bpftime_backend(ctx, 2).is_null()) {
            let rc = detach(ctx);
            return_if!(rc != 0, rc);
            return arm(ctx);
        }
        // A busy callback still pins the mapping. Keep the context so a
        // retry must detach it before reusing the mapping.
        for create in [true, false] {
            if !ctx.is_null() {
                let rc = bpftime_attach_ctx_destroy(ctx);
                return_if!(rc < 0, rc);
                CTX.store(null_mut(), Release);
            }
            if create {
                ctx = bpftime_attach_ctx_create();
                return_if!(!ctx.is_null() && initialize(ctx).is_some(), 0);
            }
        }
        bpftime_destroy_global_shm();
        INVALID
    });
    #[cfg(target_os = "linux")]
    if rc == 0 {
        start_agent_ipc();
    }
    rc
}
unsafe fn initialize(ctx: Ptr) -> Option<()> {
    // Registration and initial arming share exclusive access to the new context.
    unsafe {
        CTX.store(ctx, Release);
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
    let old = unsafe { suppress_callbacks(true) };
    let mut failed = 0;
    let rc = unsafe { bpftime_attach_ctx_init_from_handlers(ctx, &mut failed) };
    unsafe { suppress_callbacks(old) };
    let pid = getpid();
    if rc < 0 || !bpftime_agent_pid(pid, true) {
        bpftime_attach_ctx_destroy_all(ctx);
        return if rc < 0 { rc } else { -11 };
    }
    ACTIVE.store(pid, Release);
    let mut buf = [0; 80];
    let (level, msg) = match failed {
        0 => (2, b"Attach successfully".as_slice()),
        n => (
            3,
            message(
                &mut buf,
                "Attach finished with ",
                n,
                " handler(s) not instantiated",
            ),
        ),
    };
    unsafe { log_emit(level, msg) };
    // A shared PID slot can survive execve or PID reuse.
    static PUBLISHED: AtomicBool = AtomicBool::new(false);
    if !PUBLISHED.swap(true, AcqRel) {
        unsafe {
            #[cfg(target_os = "linux")]
            bpftime_trace_start();
            setenv(c"BPFTIME_USED".as_ptr(), c"1".as_ptr(), 0);
        }
    }
    0
}

#[inline(never)]
pub(super) fn set_override(name: &CStr, value: &[u8]) {
    let mut buf = [0u8; 4096];
    if let Some(dst) = buf[..4095].get_mut(..value.len()) {
        dst.copy_from_slice(value);
        unsafe { setenv(name.as_ptr(), buf.as_ptr().cast(), 1) };
    }
}

#[no_mangle]
pub(super) unsafe extern "C" fn bpftime_agent_control(data: Args) {
    bpftime_agent_injected.store(true, Release);
    return_if!(update_session(Some(unsafe { bytes(data) })) != BUSY);
    #[cfg(target_os = "linux")]
    {
        start_agent_ipc();
        unsafe { forward_refresh(data) };
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_main(data: Args, resident: &mut i32) {
    bpftime_agent_injected.store(true, Release);
    *resident = 0;
    *resident = unsafe { start_agent(data) }.into();
}

// The loader supplies a nullable, NUL-terminated argument and a writable
// residency flag. Only the winning initializer may publish a context.
unsafe fn start_agent(data: Args) -> bool {
    let pid = getpid();
    return_if!(child(pid) || skip_agent(None), false);
    #[cfg(target_os = "linux")]
    let _scope = enter_loader();
    #[cfg(target_os = "linux")]
    return_if!(unsafe { forward_refresh(data) }, false);
    if let Some(control) = resident_control() {
        unsafe { control(data) };
        return false;
    }
    let args = unsafe { bytes(data) };
    let init = || {
        let rc = refresh(args);
        return_if!(rc == 0, true);
        // Failed teardown pins both the mapping and the injected library. Keep
        // the session available for refresh, detach and exit even if IPC fails.
        let pinned = rc < 0 && !CTX.load(Acquire).is_null();
        // A co-preloaded server may create the segment on its first BPF call.
        #[cfg(target_os = "linux")]
        if pinned || rc == -linux::ENOENT && !bpftime_agent_injected.load(Acquire) {
            return start_agent_ipc() || pinned;
        }
        pinned
    };
    match start(pid, init) {
        Err(READY | UPDATING) => {
            if options(args, false) {
                unsafe { bpftime_agent_control(data) };
            } else {
                #[cfg(target_os = "linux")]
                start_agent_ipc();
            }
            true
        }
        result => result.unwrap_or(false),
    }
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
    extern "C" {
        fn configure_rocm_profiler(
            v: u32,
            client: Ptr,
            init: extern "C" fn() -> bool,
            fini: extern "C" fn(),
        ) -> Ptr;
    }
    extern "C" fn init() -> bool {
        if state() == IDLE {
            start_preload()
        }
        matches!(state(), READY | UPDATING)
    }
    extern "C" fn fini() {
        update_session(None);
    }
    let enabled = env(c"BPFTIME_ROCM_ATTACH", |v| v == Some(b"1"));
    return_if!(!enabled, null_mut());
    unsafe { configure_rocm_profiler(version, client, init, fini) }
}
