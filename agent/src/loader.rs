// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use bpftime_attach_common::process_attach_callbacks_suppressed;

#[cfg(all(target_os = "linux", not(test)))]
bpftime_attach_common::preload_main!(dlsym, main = MAIN, skip_agent, start_preload());

unsafe extern "C" {
    pub(super) safe fn getpid() -> i32;
    pub(super) safe fn pthread_setcancelstate(mode: i32, previous: &mut i32) -> i32;
    safe fn usleep(us: u32) -> i32;
    fn setenv(key: Args, value: Args, overwrite: i32) -> i32;
    #[cfg(feature = "rocm")]
    fn bpftime_rocm_register(ctx: Ptr) -> i32;
    pub(super) fn dlsym(handle: Ptr, symbol: Args) -> Ptr;
    #[cfg(target_os = "linux")]
    fn prctl(opt: i32, ...) -> i32;
    #[cfg(target_os = "linux")]
    static program_invocation_short_name: Args;
    #[cfg(target_os = "macos")]
    fn getprogname() -> Args;
}

fn next(symbol: &CStr) -> Ptr {
    unsafe { dlsym(usize::MAX as Ptr, symbol.as_ptr()) }
}

unsafe fn bytes<'a>(p: Args) -> &'a [u8] {
    return_if!(p.is_null(), &[]);
    unsafe { CStr::from_ptr(p) }.to_bytes()
}

#[cfg(target_os = "linux")]
fn read_exe(buf: &mut [u8]) -> &[u8] {
    let path = c"/proc/self/exe".as_ptr();
    let n = unsafe {
        bpftime_attach_common::linux!(267, 78, -100isize, path, buf.as_mut_ptr(), buf.len(), 0, 0)
    };
    buf.get(..n as usize).unwrap_or_default()
}

fn skip_agent(argv: Option<&CStr>) -> bool {
    let cfg = unsafe { &*agent_config() };
    return_if!(cfg.invalid_process_filter, true);
    let [allow, deny] =
        [&cfg.allow_process, &cfg.deny_process].map(|s| unsafe { bytes(s.as_ptr()) });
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

const CONTROL: &CStr = c"bpftime_agent_control";
type Control = unsafe extern "C" fn(Args);

#[no_mangle]
static bpftime_agent_injected: AtomicBool = AtomicBool::new(true);

// Zero-initialized in .bss: 0 means no hook installed, `id + 1` stores the active hook id.
#[cfg(all(target_os = "linux", feature = "bpftime_frida"))]
static DLOPEN_HOOK: AtomicI32 = AtomicI32::new(0);

#[cfg(all(target_os = "linux", feature = "bpftime_frida"))]
unsafe extern "C" fn on_dlopen_return(_: Ptr, _: Ptr, _: usize, _: *mut u64) -> i32 {
    let active = || matches!(ACTIVE.load(Acquire), pid if pid != 0 && pid == getpid());
    return_if!(!active(), 0);
    // Nested dlopen calls hit STATE == UPDATING and return BUSY immediately.
    run(UPDATING, || {
        return_if!(!active(), 0);
        bpftime_attach_ctx_attach_uninstantiated(CTX.load(Acquire))
    });
    0
}

#[cfg(all(target_os = "linux", feature = "bpftime_frida"))]
fn arm_dlopen_hook(ctx: Ptr) {
    return_if!(DLOPEN_HOOK.load(Acquire) != 0);
    let mut target = unsafe { dlsym(null_mut(), c"dlopen".as_ptr()) };
    if target.is_null() {
        target = next(c"dlopen");
    }
    return_if!(target.is_null());
    with_attach_writer(|| {
        let mgr = bpftime_backend(ctx, 7).cast::<bpftime_frida::Manager>();
        return_if!(mgr.is_null());
        if let Ok(id) = unsafe { (*mgr).attach(target, 7, on_dlopen_return, null_mut()) } {
            DLOPEN_HOOK.store(id + 1, Release);
        }
    });
}

#[cfg(not(all(target_os = "linux", feature = "bpftime_frida")))]
fn arm_dlopen_hook(_: Ptr) {}

#[cfg(all(target_os = "linux", feature = "bpftime_frida"))]
fn disarm_dlopen_hook(ctx: Ptr) {
    let raw = DLOPEN_HOOK.swap(0, AcqRel);
    return_if!(raw <= 0 || ctx.is_null());
    with_attach_writer(|| {
        let mgr = bpftime_backend(ctx, 7).cast::<bpftime_frida::Manager>();
        if !mgr.is_null() {
            let _ = unsafe { (*mgr).detach(raw - 1) };
        }
    });
}

#[cfg(not(all(target_os = "linux", feature = "bpftime_frida")))]
fn disarm_dlopen_hook(_: Ptr) {}

#[cfg(not(test))]
#[used]
#[cfg_attr(target_os = "linux", link_section = ".fini_array")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_term_func")]
static FINI: extern "C" fn() = fini;

// Trace end takes the published trace and leave_shm removes only our PID.
// A publisher overtaken by exit repeats this after its last write.
pub(super) extern "C" fn fini() {
    return_if!(STATE.swap(EXITING, AcqRel) == IDLE);
    unsafe { process_attach_callbacks_suppressed.store(true, Release) };
    let pid = getpid();
    let active = ACTIVE.swap(0, AcqRel);

    // A fork child owns at most its own slot, never the parent's trace.
    let owner = OWNER.load(Acquire) == pid;
    return_if!(!owner && active != pid);
    #[cfg(target_os = "linux")]
    if owner {
        bpftime_trace_end();
    }
    leave_shm(pid, false);
}

// The first force_reinit wins. Apply overrides only after admission.
fn values<'a>(args: &'a [u8], key: &'static [u8]) -> impl Iterator<Item = &'a [u8]> {
    args.split(|b| matches!(b, b';' | b' ' | b'\t'))
        .filter_map(|s| s.strip_prefix(key))
}

fn detach(ctx: Ptr) -> i32 {
    ACTIVE.store(0, Release);
    disarm_dlopen_hook(ctx);
    // Refresh reuses this mapping. Keep its PID registered until exit.
    core::ptr::NonNull::new(ctx).map_or(0, |_| bpftime_attach_ctx_destroy_all(ctx))
}

fn update_session(data: Option<&[u8]>) -> i32 {
    return_if!(child(getpid()), INVALID);
    let apply = || {
        data.map_or_else(
            || {
                let rc = detach(CTX.load(Acquire));
                #[cfg(target_os = "linux")]
                if rc == 0 {
                    // Restore default Yama ptrace_scope after explicit detach.
                    unsafe { prctl(0x5961_6d61, 0usize, 0usize, 0usize, 0usize) };
                }
                rc
            },
            refresh,
        )
    };
    run(UPDATING, apply)
}

fn refresh(_data: &[u8]) -> i32 {
    let ctx = CTX.load(Acquire);
    if let Some(Err(rc)) = ctx.is_null().then(|| unsafe { open_shm() }) {
        return rc;
    }
    #[cfg(feature = "cuda")]
    {
        let dir = values(_data, b"cuda_late_ptx_dir=").last();
        let disable = values(_data, b"cuda_disable_cuobjdump=")
            .last()
            .is_some_and(|v| v.starts_with(b"1"));
        if dir.is_some() || disable {
            bpftime_nv_attach_impl::set_late_ptx(dir, disable);
        }
    }
    // The last registered backend distinguishes a pinned partial setup.
    if !ctx.is_null() && (!cfg!(target_os = "linux") || !bpftime_backend(ctx, 2).is_null()) {
        let rc = detach(ctx);
        return_if!(rc != 0, rc);
        return unsafe { arm(ctx) };
    }
    let rc = bpftime_attach_ctx_destroy(ctx);
    return_if!(rc < 0, rc);
    let ctx = bpftime_attach_ctx_create();
    CTX.store(ctx, Release);
    return_if!(!ctx.is_null() && unsafe { initialize(ctx) }.is_some(), 0);
    // Busy callbacks pin both the mapping and the context for a retry.
    let rc = bpftime_attach_ctx_destroy(ctx);
    return_if!(rc < 0, rc);
    CTX.store(null_mut(), Release);
    unsafe { bpftime_destroy_global_shm() };
    INVALID
}

unsafe fn initialize(ctx: Ptr) -> Option<()> {
    // Registration and initial arming share exclusive access to the new context.
    #[cfg(feature = "bpftime_frida")]
    (unsafe { bpftime_frida::register(ctx) } >= 0).then_some(())?;
    #[cfg(feature = "bpftime_inline_hook")]
    (unsafe { bpftime_inline_hook::register(ctx) } >= 0).then_some(())?;
    #[cfg(feature = "bpftime_trap")]
    (unsafe { bpftime_trap::register(ctx) } >= 0).then_some(())?;
    #[cfg(feature = "cuda")]
    core::ptr::NonNull::new(unsafe { bpftime_nv_attach_impl::bpftime_cuda_factory(ctx) })?;
    #[cfg(feature = "rocm")]
    (unsafe { bpftime_rocm_register(ctx) } >= 0).then_some(())?;
    #[cfg(target_os = "linux")]
    (unsafe { bpftime_trace_register(ctx) } >= 0).then_some(())?;
    (unsafe { arm(ctx) } == 0).then_some(())?;

    // A shared PID slot can survive execve. Start the trace once per new context,
    // including a first attach deferred until a refresh finds shared memory.
    #[cfg(target_os = "linux")]
    unsafe {
        bpftime_trace_start()
    };
    // Only mutate process environment during single-threaded preload startup.
    if !bpftime_agent_injected.load(Acquire) {
        unsafe { setenv(c"BPFTIME_USED".as_ptr(), c"1".as_ptr(), 0) };
    }
    Some(())
}

unsafe fn arm(ctx: Ptr) -> i32 {
    return_if!(STATE.load(Acquire) == EXITING, INVALID);
    let old = suppress_callbacks(true);
    let failed = ctx_run(ctx, 0, -1);
    suppress_callbacks(old);
    let pid = getpid();
    if failed < 0 || STATE.load(Acquire) == EXITING || !bpftime_agent_pid(pid, true) {
        bpftime_attach_ctx_destroy_all(ctx);
        return if failed < 0 { failed } else { -11 };
    }

    ACTIVE.store(pid, Release);
    // Hook native dlopen return only when uninstantiated handlers remain.
    if failed == 0 {
        unsafe { log_emit(2, b"Attach successfully") };
    } else {
        arm_dlopen_hook(ctx);
        let suffix = " handler(s) not instantiated";
        let mut buf = [0; 64];
        let msg = message(&mut buf, "Attach finished with ", failed, suffix);
        unsafe { log_emit(3, msg) };
    }
    0
}

#[no_mangle]
pub(super) unsafe extern "C" fn bpftime_agent_control(data: Args) {
    let args = unsafe { bytes(data) };
    let detach_req = args == b"detach";
    if !detach_req {
        bpftime_agent_injected.store(true, Release);
        if STATE.load(Acquire) == IDLE {
            let _ = start_agent(|| (!data.is_null()).then(|| unsafe { CStr::from_ptr(data) }));
            return;
        }
    }
    let req = (!detach_req).then_some(args);
    let mut rc = update_session(req);
    let mut retries = 0..100;
    while rc == BUSY && (detach_req || retries.next().is_some()) {
        usleep(10000);
        rc = update_session(req);
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_main(data: Args, resident: &mut i32) {
    let args = unsafe { bytes(data) };
    if args == b"detach" {
        let other = next(CONTROL);
        if !other.is_null() && other != bpftime_agent_control as Ptr {
            unsafe { core::mem::transmute::<Ptr, Control>(other)(data) };
        } else {
            unsafe { bpftime_agent_control(data) };
        }
        *resident = 0;
        return;
    }
    bpftime_agent_injected.store(true, Release);
    // Defer reading the loader's optional string until after process admission.
    *resident = start_agent(|| (!data.is_null()).then(|| unsafe { CStr::from_ptr(data) })).into();
}

// Only the winning initializer may publish a context.
fn start_agent<'a>(args: impl FnOnce() -> Option<&'a CStr>) -> bool {
    return_if!(child(getpid()) || skip_agent(None), false);
    let data = args();
    let args = data.map_or(&[][..], CStr::to_bytes);
    let data = data.map_or(core::ptr::null(), CStr::as_ptr);
    let other = next(CONTROL);
    // Only the matching control symbol from another loaded object is callable.
    if !other.is_null() && other != bpftime_agent_control as Ptr {
        unsafe { core::mem::transmute::<Ptr, Control>(other)(data) };
        return false;
    }

    let rc = run(STARTING, || {
        let rc = refresh(args);
        // A failed teardown pins the library. A co-preloaded server can create SHM later.
        if CTX.load(Acquire).is_null() {
            rc
        } else {
            0
        }
    });
    return_if!(rc != BUSY, rc == 0);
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
extern "C" fn start_preload() {
    // The Darwin initializer can run before the runtime snapshots the environment.
    #[cfg(target_os = "macos")]
    {
        let cfg = unsafe { &mut *agent_config().cast_mut() };
        bootstrap(cfg);
        let name = cfg.global_shm_name.as_ptr();
        return_if!(skip_agent(None) || unsafe { bpftime_rs_shm_status(name) } != 0);
    }
    bpftime_agent_injected.store(false, Release);
    start_agent(|| Some(c""));
}

#[cfg(target_os = "linux")]
#[no_mangle]
extern "C" fn _bpftime__setup_syscall_trace_callback(hook: Option<&mut syscall_ffi::Hook>) {
    if let Some(hook) = hook.filter(|_| !skip_agent(None)) {
        install_syscall_hook(hook);
        start_agent(|| Some(c""));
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
    return_if!(env(c"BPFTIME_ROCM_ATTACH", |v| v != Some(b"1")), null_mut());
    unsafe { configure_rocm_profiler(version, client, init, fini) }
}

#[test]
fn exit_during_update() {
    extern crate std;
    if std::env::var_os("BPFTIME_TEST_EXIT").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "loader::exit_during_update"])
            .env("BPFTIME_TEST_EXIT", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }

    // An unsupported event leaves one failed handler in a real shared session.
    // Exit must reject a later arm and reclaim a racing PID publication.
    let pid = getpid();
    std::env::set_var(
        "BPFTIME_GLOBAL_SHM_NAME",
        std::format!("bpftime-exit-{pid}"),
    );
    unsafe { bpftime_initialize_global_shm(0) };
    assert!(bpftime_global_shm_is_initialized());
    let registered = || {
        unsafe { pid_slots(false) }
            .unwrap()
            .iter()
            .any(|slot| slot.load(Acquire) == pid)
    };
    assert_eq!(
        run(STARTING, || {
            assert!(custom_event(-1, 9999, c"missing") >= 0);
            let rc = refresh(b"");
            assert!(registered());
            let mut logs = [LogRecord::EMPTY; 8];
            let n = drain_logs(&mut logs);
            assert!(logs[..n].iter().any(|log| log.level == 3
                && &log.data[..log.len as usize]
                    == b"Attach finished with 1 handler(s) not instantiated"));

            std::thread::spawn(|| -> () { fini() }).join().unwrap();
            assert!(!registered());
            let ctx = CTX.load(Acquire);
            assert_eq!(unsafe { arm(ctx) }, INVALID);
            assert!(!registered());
            assert!(bpftime_agent_pid(pid, true));
            assert!(registered());
            rc
        }),
        0
    );
    assert_eq!(STATE.load(Acquire), EXITING);
    assert_eq!(ACTIVE.load(Acquire), 0);
    assert!(!registered());
    assert_eq!(bpftime_attach_ctx_destroy(CTX.swap(null_mut(), AcqRel)), 0);
    unsafe { bpftime_destroy_global_shm() };
    unsafe { bpftime_remove_global_shm() };
}
