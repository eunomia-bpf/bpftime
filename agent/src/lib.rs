//! Panic-free, allocation-free agent admission and process lifecycle core.
#![no_std]
#![deny(clippy::unwrap_used, clippy::expect_used)]

#[cfg(not(feature = "filter-only"))]
mod ffi;
mod filter;
#[cfg(not(feature = "filter-only"))]
mod ipc;
#[cfg(not(feature = "filter-only"))]
mod core {
    use crate::ffi::*;
    use crate::ipc;
    use core::ffi::c_char;
    #[cfg(not(test))]
    use core::ffi::c_void;
    #[cfg(any(not(test), target_os = "macos"))]
    use core::ffi::CStr;
    use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicUsize, Ordering};
    const UNINITIALIZED: u8 = 0;
    const INITIALIZING: u8 = 1;
    const READY: u8 = 2;
    const EXITING: u8 = 3;
    static STATE: AtomicU8 = AtomicU8::new(UNINITIALIZED);
    static INIT_PID: AtomicI32 = AtomicI32::new(0);
    static SESSION_ATTACHED: AtomicBool = AtomicBool::new(false);
    static CTX_CONSTRUCTED: AtomicBool = AtomicBool::new(false);
    static CONTROL: AtomicU8 = AtomicU8::new(0);
    static EXIT_QUIESCED: AtomicBool = AtomicBool::new(false);
    static ORIG_MAIN: AtomicUsize = AtomicUsize::new(0);
    // Frida and the text transformer write this exported byte directly.
    #[no_mangle]
    pub static mut injected_with_frida: bool = true;
    #[no_mangle]
    pub extern "C" fn bpftime_agent_state() -> u8 {
        STATE.load(Ordering::SeqCst)
    }
    #[no_mangle]
    pub extern "C" fn bpftime_agent_init_pid() -> i32 {
        INIT_PID.load(Ordering::Acquire)
    }
    #[no_mangle]
    pub extern "C" fn bpftime_agent_ctx_ready() -> bool {
        CTX_CONSTRUCTED.load(Ordering::Acquire)
    }
    struct LoaderScope;
    impl LoaderScope {
        fn new() -> Self {
            unsafe {
                bpftime_agent_backend_loader_enter();
            }
            Self
        }
    }
    impl Drop for LoaderScope {
        fn drop(&mut self) {
            unsafe {
                bpftime_agent_backend_loader_exit();
            }
        }
    }
    // One attempt: a stopped owner or an inherited held byte must fail open.
    fn control_lock() -> bool {
        let pid = INIT_PID.load(Ordering::Acquire);
        !EXIT_QUIESCED.load(Ordering::Acquire)
            && (pid == 0 || pid == unsafe { getpid() })
            && CONTROL
                .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
    }
    fn control_unlock() {
        CONTROL.store(0, Ordering::Release);
    }
    #[no_mangle]
    pub extern "C" fn bpftime_agent_dlopen_attach() {
        if !control_lock() {
            return;
        }
        if SESSION_ATTACHED.load(Ordering::Acquire) {
            // The backend catches its legacy exception boundary and never
            // propagates an allocation failure through dlopen.
            unsafe {
                let _ = bpftime_agent_backend_attach_new();
            }
        }
        control_unlock();
    }
    #[no_mangle]
    pub extern "C" fn bpftime_agent_perform_detach() -> i32 {
        if !control_lock() {
            return -11;
        }
        SESSION_ATTACHED.store(false, Ordering::Release);
        INIT_PID.store(0, Ordering::Release);
        let mut rc = 0;
        if !CTX_CONSTRUCTED.load(Ordering::Acquire) {
            STATE.store(UNINITIALIZED, Ordering::SeqCst);
        } else {
            rc = unsafe { bpftime_agent_backend_detach() };
            if rc >= 0 {
                unsafe {
                    bpftime_agent_backend_alive_remove();
                }
            }
        }
        control_unlock();
        rc
    }
    pub(crate) fn refresh_session(data: *const c_char) -> i32 {
        if STATE.load(Ordering::SeqCst) != READY || !CTX_CONSTRUCTED.load(Ordering::Acquire) {
            unsafe {
                bpftime_agent_backend_log(0, b"agent_control: agent not ready\0".as_ptr());
            }
            return -22;
        }
        if !control_lock() {
            return -11;
        }
        let _loader = LoaderScope::new();
        let mut rc = unsafe { bpftime_agent_backend_shm_lock() };
        if rc != 0 {
            control_unlock();
            return rc;
        }
        SESSION_ATTACHED.store(false, Ordering::Release);
        INIT_PID.store(0, Ordering::Release);
        let mut failed = 0;
        rc = unsafe { bpftime_agent_backend_refresh_handlers(data, &mut failed) };
        if rc == 0 && !unsafe { bpftime_agent_backend_alive_add() } {
            unsafe {
                let _ = bpftime_agent_backend_detach();
            }
            rc = -11;
        }
        if rc == 0 {
            SESSION_ATTACHED.store(true, Ordering::Release);
            INIT_PID.store(unsafe { getpid() }, Ordering::Release);
            unsafe {
                bpftime_agent_backend_attach_result(failed);
            }
            ipc::bpftime_agent_start_ipc(unsafe { injected_with_frida }, unsafe {
                bpftime_agent_backend_ipc_enabled()
            });
        }
        unsafe {
            bpftime_agent_backend_shm_unlock();
        }
        control_unlock();
        rc
    }
    #[no_mangle]
    pub extern "C" fn bpftime_agent_quiesce() {
        if EXIT_QUIESCED.swap(true, Ordering::AcqRel) {
            return;
        }
        // Stop BPF dispatch before libc/DSO teardown unmaps runtime SHM. The
        // syscall global is cleared while its original entry stays published.
        unsafe {
            bpftime_agent_backend_set_suppressed(true);
            bpftime_agent_backend_stop_syscall();
            if CTX_CONSTRUCTED.load(Ordering::Acquire) && bpftime_agent_backend_shm_initialized() {
                bpftime_agent_backend_alive_remove();
            }
        }
        #[cfg(target_os = "linux")]
        ipc::stop_server();
        STATE.store(EXITING, Ordering::SeqCst);
    }
    fn main_impl(data: *const c_char, stay: *mut i32) {
        let pid = unsafe { getpid() };
        let previous_pid = INIT_PID.load(Ordering::Acquire);
        if previous_pid != 0 && pid != previous_pid
            || unsafe { bpftime_agent_backend_should_skip(core::ptr::null()) }
        {
            unsafe {
                *stay = 0;
            }
            return;
        }
        INIT_PID.store(pid, Ordering::Release);
        let _loader = LoaderScope::new();
        unsafe {
            bpftime_agent_backend_install_logger();
        }
        if unsafe { bpftime_agent_backend_shm_available() } != 0 {
            unsafe {
                *stay = 0;
            }
            return;
        }
        let force = ipc::bpftime_agent_parse_force_reinit(data);
        #[cfg(target_os = "linux")]
        if ipc::bpftime_agent_try_forward(data) {
            unsafe {
                *stay = 0;
            }
            return;
        }
        if let Some(existing) = ipc::find_other(bpftime_agent_control) {
            unsafe {
                existing(data);
                *stay = 0;
            }
            return;
        }
        if let Err(actual) = STATE.compare_exchange(
            UNINITIALIZED,
            INITIALIZING,
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            if actual != READY {
                unsafe {
                    *stay = 0;
                }
                return;
            }
            if !force {
                ipc::bpftime_agent_start_ipc(unsafe { injected_with_frida }, unsafe {
                    bpftime_agent_backend_ipc_enabled()
                });
                return;
            }
            let _ = refresh_session(data);
            unsafe {
                *stay = 1;
            }
            return;
        }
        if !control_lock() {
            STATE.store(UNINITIALIZED, Ordering::SeqCst);
            unsafe {
                *stay = 0;
            }
            return;
        }
        let fail = |recorded: bool| {
            unsafe {
                bpftime_agent_backend_reset_syscall();
                if CTX_CONSTRUCTED.swap(false, Ordering::AcqRel) {
                    bpftime_agent_backend_destroy();
                }
                INIT_PID.store(0, Ordering::Release);
                if recorded {
                    bpftime_agent_backend_alive_remove();
                }
                bpftime_agent_backend_shm_unlock();
            }
            STATE.store(UNINITIALIZED, Ordering::SeqCst);
            control_unlock();
        };
        let mut rc = unsafe { bpftime_agent_backend_shm_lock() };
        if rc == 0 {
            rc = unsafe { bpftime_agent_backend_shm_open(injected_with_frida) };
        }
        if rc != 0 {
            fail(false);
            return;
        }
        rc = unsafe { bpftime_agent_backend_construct(data) };
        if rc != 0 {
            fail(false);
            return;
        }
        CTX_CONSTRUCTED.store(true, Ordering::Release);
        let mut failed = 0;
        rc = unsafe { bpftime_agent_backend_init_handlers(&mut failed) };
        if rc != 0 {
            fail(false);
            return;
        }
        unsafe {
            bpftime_agent_backend_syscall_exec();
        }
        if !unsafe { bpftime_agent_backend_alive_add() } {
            fail(false);
            return;
        }
        unsafe {
            bpftime_agent_backend_shm_unlock();
        }
        ipc::bpftime_agent_start_ipc(unsafe { injected_with_frida }, unsafe {
            bpftime_agent_backend_ipc_enabled()
        });
        unsafe {
            *stay = 1;
        }
        SESSION_ATTACHED.store(true, Ordering::Release);
        INIT_PID.store(pid, Ordering::Release);
        control_unlock();
        STATE.store(READY, Ordering::SeqCst);
        unsafe {
            bpftime_agent_backend_attach_result(failed);
        }
    }
    #[no_mangle]
    pub extern "C" fn bpftime_agent_main(data: *const c_char, stay: *mut i32) {
        unsafe {
            injected_with_frida = true;
        }
        main_impl(data, stay);
    }
    #[no_mangle]
    pub extern "C" fn bpftime_agent_main_with_current_injection(
        data: *const c_char,
        stay: *mut i32,
    ) {
        main_impl(data, stay);
    }
    #[no_mangle]
    pub extern "C" fn bpftime_agent_control(data: *const c_char) {
        unsafe {
            injected_with_frida = true;
            bpftime_agent_backend_install_logger();
        }
        let _ = refresh_session(data);
    }
    type MainFn = extern "C" fn(i32, *mut *mut c_char, *mut *mut c_char) -> i32;
    #[cfg(not(test))]
    type LibcStart = extern "C" fn(
        MainFn,
        i32,
        *mut *mut c_char,
        Option<MainFn>,
        Option<extern "C" fn()>,
        Option<extern "C" fn()>,
        *mut c_void,
    ) -> i32;
    #[cfg(target_os = "linux")]
    extern "C" fn hooked_main(argc: i32, argv: *mut *mut c_char, envp: *mut *mut c_char) -> i32 {
        unsafe {
            injected_with_frida = false;
            let mut resident = 0;
            main_impl(b"\0".as_ptr().cast(), &mut resident);
            let main: MainFn = core::mem::transmute(ORIG_MAIN.load(Ordering::Acquire));
            let rc = main(argc, argv, envp);
            bpftime_agent_quiesce();
            rc
        }
    }
    #[cfg(target_os = "linux")]
    #[no_mangle]
    pub extern "C" fn bpftime_hooked_main(
        argc: i32,
        argv: *mut *mut c_char,
        envp: *mut *mut c_char,
    ) -> i32 {
        hooked_main(argc, argv, envp)
    }
    #[cfg(target_os = "linux")]
    #[cfg(not(test))]
    #[no_mangle]
    pub extern "C" fn __libc_start_main(
        main: MainFn,
        argc: i32,
        argv: *mut *mut c_char,
        init: Option<MainFn>,
        fini: Option<extern "C" fn()>,
        rtld_fini: Option<extern "C" fn()>,
        stack_end: *mut c_void,
    ) -> i32 {
        ORIG_MAIN.store(main as usize, Ordering::Release);
        let orig: LibcStart = unsafe {
            core::mem::transmute(dlsym(RTLD_NEXT, b"__libc_start_main\0".as_ptr().cast()))
        };
        let mut argv0 = core::ptr::null();
        if argc > 0 && !argv.is_null() && !unsafe { *argv }.is_null() {
            let p = unsafe { *argv };
            let bytes = unsafe { CStr::from_ptr(p) }.to_bytes();
            argv0 = p;
            if let Some(at) = bytes.iter().rposition(|c| *c == b'/') {
                argv0 = unsafe { p.add(at + 1) };
            }
        }
        if unsafe { bpftime_agent_backend_should_skip(argv0) } {
            return orig(main, argc, argv, init, fini, rtld_fini, stack_end);
        }
        orig(hooked_main, argc, argv, init, fini, rtld_fini, stack_end)
    }
    #[cfg(target_os = "macos")]
    #[no_mangle]
    pub extern "C" fn bpftime_agent_darwin_shm_ready() -> bool {
        let name = unsafe { bpftime_agent_backend_shm_name() };
        if name.is_null() {
            return false;
        }
        let name = unsafe { CStr::from_ptr(name) }.to_bytes();
        let prefix = b"/tmp/boost_interprocess/";
        if name.is_empty() || prefix.len() + name.len() >= 320 {
            return false;
        }
        let mut path = [0u8; 320];
        unsafe {
            core::ptr::copy_nonoverlapping(prefix.as_ptr(), path.as_mut_ptr(), prefix.len());
            core::ptr::copy_nonoverlapping(
                name.as_ptr(),
                path.as_mut_ptr().add(prefix.len()),
                name.len(),
            );
            access(path.as_ptr().cast(), 0) == 0
        }
    }
    #[cfg(target_os = "macos")]
    extern "C" fn darwin_entry() {
        if unsafe { bpftime_agent_backend_should_skip(core::ptr::null()) }
            || !bpftime_agent_darwin_shm_ready()
        {
            return;
        }
        unsafe {
            injected_with_frida = false;
        }
        let mut resident = 0;
        main_impl(b"\0".as_ptr().cast(), &mut resident);
    }
    #[cfg(target_os = "macos")]
    #[used]
    #[link_section = "__DATA,__mod_init_func"]
    static DARWIN_AGENT_ENTRY: extern "C" fn() = darwin_entry;
}
// runtime's static archive supplies the sole rust_eh_personality for the
// combined C++/Rust link; a second strong definition here would collide.
#[cfg(not(test))]
#[panic_handler]
fn panic(_: &::core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}
