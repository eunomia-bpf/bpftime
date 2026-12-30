// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
pub(super) use bpftime_runtime::sys::os::getpid;
#[cfg(target_os = "linux")]
use bpftime_syscall_trace::{bpftime_trace_register, install_syscall_hook, syscall_ffi::Hook};
use core::{ffi::*, ptr::*};

static CTX: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

#[cfg(all(target_os = "linux", not(test)))]
bpftime_attach_common::preload_main!(dlsym, main = MAIN, skip_agent, start_preload());

#[cfg(all(feature = "rocm", not(test)))]
type RocmInit = extern "C" fn() -> bool;
type Sym = Option<NonNull<c_void>>;
type Text = Option<NonNull<c_char>>;
type Ctrl = unsafe extern "C" fn(Text);
unsafe extern "C" {
    pub(super) safe fn pthread_setcancelstate(mode: i32, previous: &mut i32) -> i32;
    safe fn usleep(us: u32) -> i32;
}
extern "C" {
    fn setenv(key: NonNull<u8>, value: NonNull<u8>, overwrite: i32) -> i32;
    fn dlsym(handle: Addr, symbol: Str) -> Addr;
    #[cfg(feature = "rocm")]
    fn bpftime_rocm_register(ctx: Addr) -> i32;
    #[cfg(all(feature = "rocm", not(test)))]
    fn configure_rocm_profiler(_: u32, _: Sym, _: RocmInit, _: extern "C" fn()) -> Sym;
    #[cfg(target_os = "linux")]
    static program_invocation_short_name: Text;
}

fn sym(next: bool, name: &CStr) -> Sym {
    let handle = without_provenance_mut(if next { usize::MAX } else { 0 });
    NonNull::new(unsafe { dlsym(handle, name.as_ptr()) })
}

fn skip_agent(argv: Option<&CStr>) -> bool {
    let cfg = unsafe { &*agent_config() };
    return_if!(cfg.invalid_process_filter, true);
    return_if!(cfg.allow_process[0] == 0 && cfg.deny_process[0] == 0, false);
    let [allow, deny] = [&cfg.allow_process, &cfg.deny_process].map(|arr| arr.map(|ch| ch as u8));
    let [allow, deny] = [&allow, &deny].map(|arr| arr.split(|&ch| ch == 0).next().unwrap_or(&[]));
    #[cfg(target_os = "linux")]
    let (mut buf, fallback) = ([0u8; 4096], unsafe { program_invocation_short_name });
    #[cfg(target_os = "linux")]
    let len = linux::readlink_exe(&mut buf);
    #[cfg(target_os = "macos")]
    let (buf, len, fallback) = ([0u8; 0], 0, NonNull::new(sys::os::getprogname().cast_mut()));
    let alt = || fallback.map(|ptr| unsafe { CStr::from_ptr(ptr.as_ptr()) });
    let name = argv.or_else(alt).map_or(&[][..], CStr::to_bytes);
    filtered(deny, allow, name, &buf[..len])
}

#[no_mangle]
static bpftime_agent_injected: AtomicBool = AtomicBool::new(true);

fn dlopen_hook(ctx: Addr, arm: bool) {
    // Zero-initialized in .bss: 0 means no hook installed, `id + 1` stores the active hook id.
    const SHIFT: u32 = usize::BITS / 2;
    const MASK: usize = (1usize << SHIFT) - 1;
    static HOOKS: [AtomicI32; 3] = [const { AtomicI32::new(0) }; 3];
    static EPOCH: AtomicUsize = AtomicUsize::new(0);
    fn on_dlopen(phase: usize, _: &mut [u8]) -> Result<u64, i32> {
        let state = some_or_return!(thread_state(), Ok(0));
        let (ep, raw) = (EPOCH.load(Acquire) & MASK, state.dlopen_state.get());
        let st = if raw >> SHIFT == ep { raw & MASK } else { 0 };
        let steps = [st | 1, (st << 1) & MASK, (st >> 1) & !1];
        let &next = some_or_return!(steps.get(phase.wrapping_sub(1)), Ok(0));
        state.dlopen_state.set((ep << SHIFT) | next);
        if phase == 3 && (st & 2) != 0 && next == 0 && ACTIVE.load(Acquire) == getpid() {
            // Nested dlopen calls hit STATE == UPDATING and return BUSY immediately.
            run(UPDATING, || {
                return_if!(ACTIVE.load(Acquire) != getpid(), 0);
                ctx_run(CTX.load(Acquire), 1, -1)
            });
        }
        Ok(0)
    }
    return_if!(!cfg!(target_os = "linux") || ctx.is_null() || (HOOKS[0].load(Acquire) != 0) == arm);
    let disarm = || {
        let ids = HOOKS.iter().map(|slot| slot.swap(0, AcqRel));
        ids.filter(|&id| id > 0)
            .for_each(|id| _ = detach_callback(ctx, 7, id - 1));
    };
    EPOCH.fetch_add(1, Release);
    return_if!(!arm, disarm());
    let find = |nm| sym(false, nm).or_else(|| sym(true, nm));
    // Hook _dl_catch_exception instead of dlopen return so dlopen sees the real
    // caller return address ($ORIGIN). Track per-thread nesting to ignore dlsym,
    // and fail closed when _dl_catch_exception is unavailable.
    let (open, catch) = some_or_return!(find(c"dlopen").zip(find(c"_dl_catch_exception")));
    let specs = [(open, 6, 1), (catch, 6, 2), (catch, 7, 3)];
    for (slot, (target, ty, phase)) in HOOKS.iter().zip(specs) {
        let id = attach_callback(ctx, ty, target.addr().get(), Callback::Fn(on_dlopen, phase));
        return_if!(id < 0, disarm());
        slot.store(id + 1, Release);
    }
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
    process_attach_callbacks_suppressed.store(true, Release);
    let (pid, active) = (getpid(), ACTIVE.swap(0, AcqRel));
    // A fork child owns at most its own slot, never the parent's trace.
    let owner = OWNER.load(Acquire) == pid;
    return_if!(!owner && active != pid);
    owner.then(|| notify_backends(None, false));
    leave_shm(pid, false);
}

fn detach(ctx: Addr) -> i32 {
    ACTIVE.store(0, Release);
    dlopen_hook(ctx, false);
    // Refresh reuses this mapping. Keep its PID registered until exit.
    NonNull::new(ctx).map_or(0, |_| ctx_run(ctx, 5, -1))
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
            // Restore default Yama ptrace_scope after explicit detach.
            #[cfg(target_os = "linux")]
            (rc == 0).then(|| unsafe { sys!(SYS_PRCTL, 0x5961_6d61, 0usize) });
            rc
        });
        return_if!(!retry || rc != BUSY || retries.next().is_none(), rc);
        usleep(10000);
    }
}

fn refresh(args: &[u8]) -> i32 {
    let ok = |rc| (rc >= 0).then_some(()).ok_or(rc);
    let ctx = CTX.load(Acquire);
    if ctx.is_null() {
        status!(unsafe { initialize_global_shm(1, false) });
    } else if !cfg!(target_os = "linux") || has_backend(ctx, 2) {
        // The last registered backend distinguishes a pinned partial setup.
        status!(ok(detach(ctx)));
        return arm(ctx, args);
    }
    status!(ok(close_context(ctx)));
    let ctx = create_context();
    CTX.store(ctx, Release);
    return_if!(initialize(ctx, args), 0);
    // Busy callbacks pin both the mapping and the context for a retry.
    status!(ok(close_context(ctx)));
    CTX.store(null_mut(), Release);
    unsafe { detach_global_shm() };
    INVALID
}

fn initialize(ctx: Addr, args: &[u8]) -> bool {
    return_if!(ctx.is_null(), false);
    // Registration and initial arming share exclusive access to the new context.
    #[cfg(uprobe = "frida")]
    return_if!(bpftime_frida::register(ctx) < 0, false);
    #[cfg(uprobe = "inline")]
    return_if!(bpftime_inline_hook::register(ctx) < 0, false);
    #[cfg(uprobe = "trap")]
    return_if!(bpftime_trap::register(ctx) < 0, false);
    #[cfg(feature = "cuda")]
    return_if!(bpftime_nv_attach_impl::bpftime_cuda_factory(ctx) < 0, false);
    #[cfg(feature = "rocm")]
    return_if!(unsafe { bpftime_rocm_register(ctx) } < 0, false);
    #[cfg(target_os = "linux")]
    return_if!(bpftime_trace_register(ctx) < 0, false);
    return_if!(arm(ctx, args) != 0, false);

    // A shared PID slot can survive execve. Notify backends once per new context,
    // including a first attach deferred until a refresh finds shared memory.
    notify_backends(None, true);
    // Only mutate process environment during single-threaded preload startup.
    if !bpftime_agent_injected.load(Acquire) {
        let cstr = |txt: &CStr| NonNull::from(txt.to_bytes_with_nul()).cast();
        unsafe { setenv(cstr(c"BPFTIME_USED"), cstr(c"1"), 0) };
    }
    true
}

fn arm(ctx: Addr, args: &[u8]) -> i32 {
    return_if!(STATE.load(Acquire) == EXITING, INVALID);
    notify_backends(Some(args), false);
    let old = suppress_callbacks(true);
    let failed = ctx_run(ctx, 0, -1);
    suppress_callbacks(old);
    let pid = getpid();
    if failed < 0 || STATE.load(Acquire) == EXITING || !bpftime_agent_pid(pid, true) {
        ctx_run(ctx, 5, -1);
        return if failed < 0 { failed } else { -11 };
    }

    ACTIVE.store(pid, Release);
    // Hook native dlopen return only when uninstantiated handlers remain.
    let (mut buf, mut num) = ([0u8; 64], core::fmt::NumBuffer::new());
    let mut msg: &[u8] = b"Attach successfully";
    if failed != 0 {
        dlopen_hook(ctx, true);
        let digits = failed.format_into(&mut num).as_bytes();
        let tail = b" handler(s) not instantiated";
        let len = maps::join(&mut buf, &[b"Attach finished with ", digits, tail]).unwrap_or(0);
        msg = &buf[..len];
    }
    log_emit(if failed == 0 { 2 } else { 3 }, msg);
    0
}

fn forward(data: Option<&CStr>) -> bool {
    let other = some_or_return!(sym(true, c"bpftime_agent_control"), false);
    let current = bpftime_agent_control as Ctrl as usize;
    return_if!(other.addr().get() == current, false);
    let arg = data.map(|txt| NonNull::from(txt.to_bytes_with_nul()).cast());
    // Only the matching control symbol from another loaded object is callable.
    unsafe { core::mem::transmute::<NonNull<c_void>, Ctrl>(other)(arg) };
    true
}

fn dispatch_control(data: Option<&CStr>, is_main: bool) -> bool {
    if data == Some(c"detach") {
        if !is_main || !forward(data) {
            update_session(None, true);
        }
        return false;
    }
    bpftime_agent_injected.store(true, Release);
    return_if!(is_main || STATE.load(Acquire) == IDLE, start_agent(data));
    update_session(Some(data.map_or(&[][..], CStr::to_bytes)), true);
    true
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_control(data: Text) {
    let raw = data.map(|ptr| unsafe { CStr::from_ptr(ptr.as_ptr()) });
    dispatch_control(raw, false);
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_main(data: Text, resident: &mut i32) {
    let raw = data.map(|ptr| unsafe { CStr::from_ptr(ptr.as_ptr()) });
    *resident = dispatch_control(raw, true).into();
}

// Only the winning initializer may publish a context.
fn start_agent(data: Option<&CStr>) -> bool {
    return_if!(child() || skip_agent(None) || forward(data), false);
    let args = data.map_or(&[][..], CStr::to_bytes);
    let rc = run(STARTING, || {
        let rc = refresh(args);
        // A failed teardown pins the library. A co-preloaded server can create SHM later.
        return_if!(!CTX.load(Acquire).is_null(), 0);
        rc
    });
    return_if!(rc != BUSY, rc == 0);
    // The first force_reinit wins. Apply overrides only after admission.
    let mut parts = args.split(|byte| matches!(byte, b';' | b' ' | b'\t'));
    let reinit = parts.find_map(|tok| tok.strip_prefix(b"force_reinit="));
    matches!(reinit, Some(b"1" | b"true" | b"yes")).then(|| update_session(Some(args), true));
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
        bootstrap(unsafe { &mut *agent_config().cast_mut() });
        return_if!(skip_agent(None) || with_shm_name(shm_status) != 0);
    }
    bpftime_agent_injected.store(false, Release);
    start_agent(Some(c""));
}

#[cfg(target_os = "linux")]
#[no_mangle]
extern "C" fn _bpftime__setup_syscall_trace_callback(hook: Option<&mut Hook>) {
    if let Some(hook) = hook.filter(|_| !skip_agent(None)) {
        install_syscall_hook(hook);
        start_agent(Some(c""));
    }
}

#[cfg(all(feature = "rocm", not(test)))]
extern "C" fn rocm_init() -> bool {
    (STATE.load(Acquire) == IDLE).then(|| start_preload());
    !matches!(STATE.load(Acquire), IDLE | STARTING | EXITING)
}
#[cfg(all(feature = "rocm", not(test)))]
extern "C" fn rocm_fini() {
    update_session(None, false);
}
#[cfg(all(feature = "rocm", not(test)))]
#[no_mangle]
unsafe extern "C" fn rocprofiler_configure(version: u32, _: Text, _: u32, client: Sym) -> Sym {
    return_if!(env(c"BPFTIME_ROCM_ATTACH", |val| val != Some(b"1")), None);
    unsafe { configure_rocm_profiler(version, client, rocm_init, rocm_fini) }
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
    unsafe { initialize_global_shm(0, false) }.unwrap();
    assert!(is_shm_initialized());
    let registered = || {
        with_pid_slots(false, |slots| {
            slots.iter().any(|slot| slot.load(Acquire) == pid)
        })
        .unwrap()
    };
    assert_eq!(
        run(STARTING, || {
            assert!(custom_event(-1, 9999, c"missing") >= 0);
            let rc = refresh(b"");
            assert!(registered());
            let mut logs = [LogRecord::EMPTY; 8];
            let count = drain_logs(&mut logs);
            assert!(logs[..count].iter().any(|log| log.level == 3
                && &log.data[..log.len as usize]
                    == b"Attach finished with 1 handler(s) not instantiated"));

            std::thread::spawn(|| -> () { fini() }).join().unwrap();
            assert!(!registered());
            assert_eq!(arm(CTX.load(Acquire), b""), INVALID);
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
    assert_eq!(close_context(CTX.swap(null_mut(), AcqRel)), 0);
    unsafe { detach_global_shm() };
    remove_global_shm();
}

#[test]
fn detach_retries_are_bounded() {
    extern crate std;
    if std::env::var_os("BPFTIME_TEST_DETACH_BUSY").is_none() {
        let mut child =
            std::process::Command::new(std::env::current_exe().expect("test executable"))
                .args(["--exact", "loader::detach_retries_are_bounded"])
                .env("BPFTIME_TEST_DETACH_BUSY", "1")
                .spawn()
                .expect("spawn bounded-retry child");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while std::time::Instant::now() < deadline {
            if let Some(status) = child.try_wait().expect("poll child") {
                assert!(status.success());
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _ = child.kill();
        let status = child.wait().expect("reap child");
        panic!("detach retry did not terminate: {status}");
    }

    STATE.store(UPDATING, Release);
    assert_eq!(update_session(None, true), BUSY);
}
