// SPDX-License-Identifier: MIT
#![no_std]
#![allow(unsafe_code)]
#[cfg(feature = "bpftime_kernel_user_map")]
use bpftime_kernel_user_map as _;

use bpftime_attach_common::{Addr as Ptr, Str as Args, *};
use bpftime_runtime::{ACTIVE_PRELOAD_PID as ACTIVE, *};
use core::ffi::{c_void, CStr};
use core::ptr::null_mut;
use core::sync::atomic::{Ordering::*, *};
#[cfg(target_os = "linux")]
use {bpftime_syscall_trace::*, dlopen::*, ipc::*, linux::dlsym, linux::pid};

#[cfg(target_os = "linux")]
mod dlopen;
#[cfg(target_os = "linux")]
mod ipc;

// Startup and refresh both have a single publisher. Exit takes the session
// permanently without waiting on another publisher or its own stack.
const IDLE: u8 = 0;
const STARTING: u8 = 1;
const READY: u8 = 2;
const UPDATING: u8 = 3;
const EXITING: u8 = 4;
const BUSY: i32 = 1;
const INVALID: i32 = -22;
const CONTROL: &CStr = c"bpftime_agent_control";

static CTX: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
static STATE: AtomicU8 = AtomicU8::new(IDLE);
static OWNER: AtomicI32 = AtomicI32::new(0);
#[no_mangle]
static bpftime_agent_injected: AtomicBool = AtomicBool::new(true);

unsafe extern "C" {
    safe fn pthread_setcancelstate(mode: i32, previous: &mut i32) -> i32;
    fn setenv(key: Args, value: Args, overwrite: i32) -> i32;
    #[cfg(feature = "rocm")]
    fn bpftime_rocm_register(ctx: Ptr) -> i32;
    #[cfg(target_os = "linux")]
    static program_invocation_short_name: Args;
    #[cfg(target_os = "macos")]
    safe fn getpid() -> i32;
    #[cfg(target_os = "macos")]
    fn dlsym(handle: Ptr, symbol: Args) -> Ptr;
    #[cfg(target_os = "macos")]
    fn getprogname() -> Args;
}
#[cfg(target_os = "macos")]
use getpid as pid;

fn message<'a>(buf: &'a mut [u8], prefix: &str, n: i32, suffix: &str) -> &'a [u8] {
    let mut digits = core::fmt::NumBuffer::new();
    let mut len = 0;
    for part in [prefix, n.format_into(&mut digits), suffix].map(str::as_bytes) {
        some_or_return!(buf.get_mut(len..len + part.len()), &[]).copy_from_slice(part);
        len += part.len();
    }
    &buf[..len]
}

fn child(p: i32) -> bool {
    let owner = OWNER.load(Acquire);
    owner != 0 && owner != p && STATE.load(Acquire) != IDLE
}

// Both entry points publish through the same claim. Exit always wins the release.
fn run(owner: u8, apply: impl FnOnce() -> i32) -> i32 {
    let transition = |from, to| STATE.compare_exchange(from, to, AcqRel, Acquire);
    let from = if owner == STARTING { IDLE } else { READY };
    let mut old = 0;
    pthread_setcancelstate(cfg!(target_os = "linux") as i32, &mut old);
    let result = match transition(from, owner) {
        Ok(previous) => {
            if previous == IDLE {
                OWNER.store(pid(), Release);
            }
            // Exit can take the session between the claim and publication.
            let rc = (STATE.load(Acquire) == owner)
                .then(apply)
                .unwrap_or(INVALID);
            if transition(owner, if rc == 0 { READY } else { previous }).is_err() {
                // Exit cannot wait on a partially initialized context. Finish
                // any publication that raced shutdown on the owning thread.
                fini();
            }
            rc
        }
        Err(IDLE | STARTING | EXITING) => INVALID,
        Err(_) => BUSY,
    };
    pthread_setcancelstate(old, &mut 0);
    result
}

fn next(symbol: &CStr) -> Ptr {
    unsafe { dlsym(usize::MAX as Ptr, symbol.as_ptr()) }
}

unsafe fn bytes<'a>(p: Args) -> &'a [u8] {
    return_if!(p.is_null(), &[]);
    unsafe { CStr::from_ptr(p) }.to_bytes()
}

fn skip_agent(argv: Option<&CStr>) -> bool {
    // Runtime bootstrap initializes agent_config; fallback points at static storage.
    unsafe {
        let cfg = &*agent_config();
        return_if!(cfg.invalid_process_filter, true);
        let [allow, deny] = [&cfg.allow_process, &cfg.deny_process].map(|s| bytes(s.as_ptr()));
        return_if!(allow.is_empty() && deny.is_empty(), false);
        #[cfg(target_os = "linux")]
        let fb = program_invocation_short_name;
        #[cfg(target_os = "macos")]
        let fb = getprogname();
        let argv = argv.map_or_else(|| bytes(fb), CStr::to_bytes);
        #[cfg(target_os = "linux")]
        return filtered(deny, allow, argv, read_exe(&mut [0; 4096]));
        #[cfg(target_os = "macos")]
        filtered(deny, allow, argv, &[])
    }
}

fn filtered(deny: &[u8], allow: &[u8], argv: &[u8], exe: &[u8]) -> bool {
    let exe = exe.strip_suffix(b" (deleted)").unwrap_or(exe);
    let names = [argv, exe].map(|s| s.rsplit(|&b| b == b'/').next().unwrap_or_default());
    let has = |l: &[u8]| {
        l.split(|&b| b == b',')
            .map(<[u8]>::trim_ascii)
            .any(|s| !s.is_empty() && names.contains(&s))
    };
    has(deny) || !allow.is_empty() && !has(allow)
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

#[cfg(not(test))]
#[used]
#[cfg_attr(target_os = "linux", link_section = ".fini_array")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_term_func")]
static FINI: extern "C" fn() = fini;

// Trace end takes the published trace and leave_shm removes only our PID.
// A publisher overtaken by exit repeats this after its last write.
extern "C" fn fini() {
    // Raw clone children do not run pthread_atfork callbacks.
    #[cfg(target_os = "linux")]
    stop_agent_ipc();
    return_if!(STATE.swap(EXITING, AcqRel) == IDLE);
    unsafe { process_attach_callbacks_suppressed.store(true, Release) };
    let p = pid();
    let active = ACTIVE.swap(0, AcqRel);
    // A fork child owns at most its own slot, never the parent's trace.
    let owner = OWNER.load(Acquire) == p;
    return_if!(!owner && active != p);
    #[cfg(target_os = "linux")]
    if owner {
        bpftime_trace_end();
    }
    leave_shm(p, false);
}

// The first force_reinit wins. Apply overrides only after admission.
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

fn detach(ctx: Ptr) -> i32 {
    ACTIVE.store(0, Release);
    // Refresh reuses this mapping. Keep its PID registered until exit.
    core::ptr::NonNull::new(ctx).map_or(0, |_| bpftime_attach_ctx_destroy_all(ctx))
}

fn update_session(data: Option<&[u8]>) -> i32 {
    return_if!(child(pid()), INVALID);
    let apply = || data.map_or_else(|| detach(CTX.load(Acquire)), refresh);
    run(UPDATING, apply)
}

fn initialize(ctx: Ptr) -> Option<()> {
    // Registration and initial arming share exclusive access to the new context.
    // A shared PID slot can survive execve. Start the trace once per new context,
    // including a first attach deferred until a refresh finds shared memory.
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
        (arm(ctx) == 0).then_some(())?;
        #[cfg(target_os = "linux")]
        bpftime_trace_start();
        setenv(c"BPFTIME_USED".as_ptr(), c"1".as_ptr(), 0);
    }
    Some(())
}

fn refresh(_data: &[u8]) -> i32 {
    let ctx = CTX.load(Acquire);
    if let Some(Err(rc)) = ctx.is_null().then(|| unsafe { open_shm() }) {
        return rc;
    }
    #[cfg(feature = "cuda")]
    {
        set(_data, b"cuda_late_ptx_dir=", c"BPFTIME_CUDA_LATE_PTX_DIR");
        let k = b"cuda_disable_cuobjdump=";
        set(_data, k, c"BPFTIME_CUDA_DISABLE_CUOBJDUMP");
    }
    // The last registered backend distinguishes a pinned partial setup.
    if !ctx.is_null() && (!cfg!(target_os = "linux") || !bpftime_backend(ctx, 2).is_null()) {
        let rc = detach(ctx);
        return_if!(rc != 0, rc);
        return arm(ctx);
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
    unsafe { bpftime_destroy_global_shm() };
    INVALID
}

fn arm(ctx: Ptr) -> i32 {
    return_if!(STATE.load(Acquire) == EXITING, INVALID);
    let old = suppress_callbacks(true);
    let failed = ctx_run(ctx, 0, -1);
    suppress_callbacks(old);
    let p = pid();
    if failed < 0 || STATE.load(Acquire) == EXITING || !bpftime_agent_pid(p, true) {
        bpftime_attach_ctx_destroy_all(ctx);
        return if failed < 0 { failed } else { -11 };
    }
    ACTIVE.store(p, Release);
    // The profiler also needs a completion marker after partial attachment.
    let (mut buf, tail) = ([0; 64], " handler(s) not instantiated");
    let msg = if failed == 0 {
        &b"Attach successfully"[..]
    } else {
        message(&mut buf, "Attach finished with ", failed, tail)
    };
    unsafe { log_emit(2 + i32::from(failed != 0), msg) };
    0
}

fn control(args: &[u8]) {
    bpftime_agent_injected.store(true, Release);
    let rc = update_session(Some(args));
    #[cfg(target_os = "linux")]
    if matches!(rc, 0 | BUSY) {
        start_agent_ipc();
        return_if!(rc == 0);
        forward_refresh(args);
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_control(data: Args) {
    control(unsafe { bytes(data) });
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_main(data: Args, resident: &mut i32) {
    bpftime_agent_injected.store(true, Release);
    // Defer reading the loader's optional string until after process admission.
    *resident = start_agent(|| (!data.is_null()).then(|| unsafe { CStr::from_ptr(data) })).into();
}

// Only the winning initializer may publish a context.
fn start_agent<'a>(args: impl FnOnce() -> Option<&'a CStr>) -> bool {
    return_if!(child(pid()) || skip_agent(None), false);
    let (args, data) = args().map_or((&[][..], core::ptr::null()), |s| (s.to_bytes(), s.as_ptr()));
    #[cfg(target_os = "linux")]
    return_if!(forward_refresh(args), false);
    let other = next(CONTROL);
    #[cfg(target_os = "linux")]
    let other = if other.is_null() { resident() } else { other };
    // Only the matching control symbol from another loaded object is callable.
    if !other.is_null() && other != bpftime_agent_control as Ptr {
        unsafe { core::mem::transmute::<Ptr, unsafe extern "C" fn(Args)>(other)(data) };
        return false;
    }
    let rc = run(STARTING, || {
        let rc = refresh(args);
        // A failed teardown pins the library. A co-preloaded server can create SHM later.
        let rc = if CTX.load(Acquire).is_null() { rc } else { 0 };
        #[cfg(target_os = "linux")]
        if rc == 0 || rc == -linux::ENOENT && !bpftime_agent_injected.load(Acquire) {
            return_if!(start_agent_ipc(), 0);
        }
        rc
    });
    return_if!(rc != BUSY, rc == 0);
    #[cfg(target_os = "linux")]
    start_agent_ipc();
    if matches!(
        values(args, b"force_reinit=").next(),
        Some(b"1" | b"true" | b"yes")
    ) {
        control(args);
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
    unsafe {
        let cfg = &mut *agent_config().cast_mut();
        bootstrap(cfg);
        return_if!(skip_agent(None) || bpftime_rs_shm_status(cfg.global_shm_name.as_ptr()) != 0);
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
    // Shutdown permanently closes the listener. Run the bind/retry and shutdown
    // checks in an isolated child away from process-wide runtime state.
    if std::env::var_os("BPFTIME_TEST_EXIT").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "exit_during_update"])
            .env("BPFTIME_TEST_EXIT", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }

    // An unsupported event leaves one failed handler in a real shared session.
    // Exit must reject a later arm and reclaim a racing PID publication.
    let pid = pid();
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

            #[cfg(target_os = "linux")]
            {
                let occupied = socket(true).unwrap();
                assert!(!start_agent_ipc());
                assert_eq!(LISTENER.load(Acquire), AVAILABLE);
                drop(occupied);
                assert!(start_agent_ipc());
            }
            std::thread::spawn(|| -> () { fini() }).join().unwrap();
            assert!(!registered());
            let ctx = CTX.load(Acquire);
            assert_eq!(arm(ctx), INVALID);
            assert!(!registered());
            assert!(bpftime_agent_pid(pid, true));
            assert!(registered());
            #[cfg(target_os = "linux")]
            {
                assert!(!start_agent_ipc());
                assert_eq!(LISTENER.load(Acquire), STOPPED);
                assert!(socket(false).is_none());
            }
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
