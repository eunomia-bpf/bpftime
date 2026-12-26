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
    fn dlsym(handle: Ptr, symbol: Args) -> Ptr;
    #[cfg(target_os = "macos")]
    fn getprogname() -> Args;
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn prctl(opt: i32, ...) -> i32;
    static program_invocation_short_name: Args;
}

fn sym(handle: Ptr, symbol: &CStr) -> Ptr {
    unsafe { dlsym(handle, symbol.as_ptr()) }
}

unsafe fn cstr<'a>(p: Args) -> Option<&'a CStr> {
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) })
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
    let bytes = |p: Args| unsafe { cstr(p) }.map_or(&[][..], CStr::to_bytes);
    let cfg = unsafe { &*agent_config() };
    return_if!(cfg.invalid_process_filter, true);
    let [allow, deny] = [&cfg.allow_process, &cfg.deny_process].map(|s| bytes(s.as_ptr()));
    return_if!(allow.is_empty() && deny.is_empty(), false);
    #[cfg(target_os = "linux")]
    let fallback = || bytes(unsafe { program_invocation_short_name });
    #[cfg(target_os = "macos")]
    let fallback = || bytes(unsafe { getprogname() });
    let name = argv.map_or_else(fallback, CStr::to_bytes);
    #[cfg(target_os = "linux")]
    return filtered(deny, allow, name, read_exe(&mut [0; 4096]));
    #[cfg(target_os = "macos")]
    filtered(deny, allow, name, &[])
}

#[no_mangle]
static bpftime_agent_injected: AtomicBool = AtomicBool::new(true);

fn dlopen_hook(ctx: Ptr, arm: bool) {
    // Zero-initialized in .bss: 0 means no hook installed, `id + 1` stores the active hook id.
    const SHIFT: u32 = usize::BITS / 2;
    const MASK: usize = (1usize << SHIFT) - 1;
    static HOOKS: [AtomicI32; 3] = [const { AtomicI32::new(0) }; 3];
    static EPOCH: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn on_dlopen(phase: Ptr, _: Ptr, _: usize, _: *mut u64) -> i32 {
        let phase = phase as usize;
        let fire = if phase == 4 {
            true
        } else {
            let state = some_or_return!(unsafe { helper_tls().as_mut() }, 0);
            let epoch = EPOCH.load(Acquire) & MASK;
            let raw = state.dlopen_state;
            let st = if raw >> SHIFT == epoch { raw & MASK } else { 0 };
            let next = match phase {
                1 => st | 1,
                2 => (st << 1) & MASK,
                3 => (st >> 1) & !1,
                _ => return 0,
            };
            state.dlopen_state = (epoch << SHIFT) | next;
            phase == 3 && (st & 2) != 0 && next == 0
        };
        if fire && ACTIVE.load(Acquire) == getpid() {
            // Nested dlopen calls hit STATE == UPDATING and return BUSY immediately.
            run(UPDATING, || {
                return_if!(ACTIVE.load(Acquire) != getpid(), 0);
                bpftime_attach_ctx_attach_uninstantiated(CTX.load(Acquire))
            });
        }
        0
    }
    return_if!(!cfg!(target_os = "linux") || ctx.is_null());
    return_if!(!arm && HOOKS[0].load(Acquire) == 0);
    with_backend_ops(ctx, 7, |ops, obj| {
        let disarm = || {
            EPOCH.fetch_add(1, Release);
            let Some(detach) = ops.detach else { return };
            for raw in HOOKS.iter().map(|s| s.swap(0, AcqRel)).filter(|&r| r > 0) {
                _ = unsafe { detach(obj, raw - 1) };
            }
        };
        return_if!(!arm, disarm());
        return_if!(HOOKS[0].load(Acquire) != 0);
        let find = |s| {
            core::ptr::NonNull::new(sym(null_mut(), s))
                .map_or_else(|| sym(usize::MAX as Ptr, s), core::ptr::NonNull::as_ptr)
        };
        let open = find(c"dlopen");
        return_if!(open.is_null());
        // Hook _dl_catch_exception instead of dlopen return so dlopen sees the real
        // caller return address ($ORIGIN). Track per-thread nesting to ignore dlsym.
        let catch = find(c"_dl_catch_exception");
        let specs: &[_] = if catch.is_null() {
            &[(open, 7, 4)]
        } else {
            &[(open, 6, 1), (catch, 6, 2), (catch, 7, 3)]
        };
        let attach = some_or_return!(ops.attach);
        EPOCH.fetch_add(1, Release);
        for (i, &(target, ty, phase)) in specs.iter().enumerate() {
            let id = unsafe { attach(obj, on_dlopen, phase as Ptr, target, ty) };
            return_if!(id < 0, disarm());
            HOOKS[i].store(id + 1, Release);
        }
    });
}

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

fn detach(ctx: Ptr) -> i32 {
    ACTIVE.store(0, Release);
    dlopen_hook(ctx, false);
    // Refresh reuses this mapping. Keep its PID registered until exit.
    core::ptr::NonNull::new(ctx).map_or(0, |_| bpftime_attach_ctx_destroy_all(ctx))
}

fn update_session(data: Option<&[u8]>, retry: bool) -> i32 {
    return_if!(child(), INVALID);
    let mut retries = 0..100;
    loop {
        let rc = run(UPDATING, || {
            if let Some(args) = data {
                return refresh(args);
            }
            let rc = detach(CTX.load(Acquire));
            #[cfg(target_os = "linux")]
            if rc == 0 {
                // Restore default Yama ptrace_scope after explicit detach.
                unsafe { prctl(0x5961_6d61, 0usize, 0usize, 0usize, 0usize) };
            }
            rc
        });
        return_if!(!retry || rc != BUSY, rc);
        return_if!(data.is_some() && retries.next().is_none(), rc);
        usleep(10000);
    }
}

fn refresh(_data: &[u8]) -> i32 {
    let ctx = CTX.load(Acquire);
    if ctx.is_null() {
        status!(unsafe { open_shm() });
    }
    #[cfg(feature = "cuda")]
    {
        let dir = values(_data, b"cuda_late_ptx_dir=").last();
        let disable = values(_data, b"cuda_disable_cuobjdump=")
            .last()
            .is_some_and(|v| v.starts_with(b"1"));
        if dir.is_some() || disable {
            set_late_ptx(dir, disable);
        }
    }
    // The last registered backend distinguishes a pinned partial setup.
    if !ctx.is_null() && (!cfg!(target_os = "linux") || !bpftime_backend(ctx, 2).is_null()) {
        let rc = detach(ctx);
        return if rc != 0 { rc } else { arm(ctx) };
    }
    let rc = bpftime_attach_ctx_destroy(ctx);
    return_if!(rc < 0, rc);
    let ctx = bpftime_attach_ctx_create();
    CTX.store(ctx, Release);
    return_if!(initialize(ctx), 0);
    // Busy callbacks pin both the mapping and the context for a retry.
    let rc = bpftime_attach_ctx_destroy(ctx);
    return_if!(rc < 0, rc);
    CTX.store(null_mut(), Release);
    unsafe { bpftime_destroy_global_shm() };
    INVALID
}

fn initialize(ctx: Ptr) -> bool {
    return_if!(ctx.is_null(), false);
    // Registration and initial arming share exclusive access to the new context.
    #[cfg(feature = "bpftime_frida")]
    return_if!(unsafe { bpftime_frida::register(ctx) } < 0, false);
    #[cfg(feature = "bpftime_inline_hook")]
    return_if!(unsafe { bpftime_inline_hook::register(ctx) } < 0, false);
    #[cfg(feature = "bpftime_trap")]
    return_if!(unsafe { bpftime_trap::register(ctx) } < 0, false);
    #[cfg(feature = "cuda")]
    return_if!(unsafe { bpftime_cuda_factory(ctx) }.is_null(), false);
    #[cfg(feature = "rocm")]
    return_if!(unsafe { bpftime_rocm_register(ctx) } < 0, false);
    #[cfg(target_os = "linux")]
    return_if!(unsafe { bpftime_trace_register(ctx) } < 0, false);
    return_if!(arm(ctx) != 0, false);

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
    true
}

fn arm(ctx: Ptr) -> i32 {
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
    let mut buf = [0; 64];
    let (level, msg) = if failed == 0 {
        (2, &b"Attach successfully"[..])
    } else {
        dlopen_hook(ctx, true);
        (3, uninstantiated(&mut buf, failed))
    };
    unsafe { log_emit(level, msg) };
    0
}

fn forward(data: Option<&CStr>) -> bool {
    let other = sym(usize::MAX as Ptr, c"bpftime_agent_control");
    let same = other == bpftime_agent_control as Ptr;
    return_if!(other.is_null() || same, false);
    let ptr = data.map_or(core::ptr::null(), CStr::as_ptr);
    // Only the matching control symbol from another loaded object is callable.
    unsafe { core::mem::transmute::<Ptr, unsafe extern "C" fn(Args)>(other)(ptr) };
    true
}

fn dispatch_control(data: Option<&CStr>, main: bool) -> bool {
    if data == Some(c"detach") {
        if !main || !forward(data) {
            update_session(None, true);
        }
        return false;
    }
    bpftime_agent_injected.store(true, Release);
    if main || STATE.load(Acquire) == IDLE {
        return start_agent(data);
    }
    update_session(Some(data.map_or(&[][..], CStr::to_bytes)), true);
    true
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_control(data: Args) {
    dispatch_control(unsafe { cstr(data) }, false);
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_main(data: Args, resident: &mut i32) {
    *resident = dispatch_control(unsafe { cstr(data) }, true).into();
}

// Only the winning initializer may publish a context.
fn start_agent(data: Option<&CStr>) -> bool {
    return_if!(child() || skip_agent(None), false);
    return_if!(forward(data), false);
    let args = data.map_or(&[][..], CStr::to_bytes);
    let rc = run(STARTING, || {
        let rc = refresh(args);
        // A failed teardown pins the library. A co-preloaded server can create SHM later.
        return_if!(!CTX.load(Acquire).is_null(), 0);
        rc
    });
    return_if!(rc != BUSY, rc == 0);
    let force = values(args, b"force_reinit=").next();
    if matches!(force, Some(b"1" | b"true" | b"yes")) {
        update_session(Some(args), true);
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
    start_agent(Some(c""));
}

#[cfg(target_os = "linux")]
#[no_mangle]
extern "C" fn _bpftime__setup_syscall_trace_callback(hook: Option<&mut syscall_ffi::Hook>) {
    if let Some(hook) = hook.filter(|_| !skip_agent(None)) {
        install_syscall_hook(hook);
        start_agent(Some(c""));
    }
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
        update_session(None, false);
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
            assert_eq!(arm(ctx), INVALID);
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
