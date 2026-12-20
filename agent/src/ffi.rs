use core::ffi::c_char;

extern "C" {
    pub fn getpid() -> i32;
    pub fn geteuid() -> u32;
    #[cfg(target_os = "macos")]
    pub fn access(path: *const c_char, mode: i32) -> i32;
    pub fn dlsym(handle: *mut core::ffi::c_void, symbol: *const c_char) -> *mut core::ffi::c_void;
    pub fn dlopen(name: *const c_char, flags: i32) -> *mut core::ffi::c_void;
    pub fn dlclose(handle: *mut core::ffi::c_void) -> i32;
    pub fn bpftime_agent_backend_loader_enter();
    pub fn bpftime_agent_backend_loader_exit();
    pub fn bpftime_agent_backend_should_skip(argv0: *const c_char) -> bool;
    pub fn bpftime_agent_backend_ipc_enabled() -> bool;
    pub fn bpftime_agent_backend_install_logger();
    pub fn bpftime_agent_backend_shm_available() -> i32;
    pub fn bpftime_agent_backend_shm_lock() -> i32;
    pub fn bpftime_agent_backend_shm_open(injected_frida: bool) -> i32;
    pub fn bpftime_agent_backend_shm_unlock();
    pub fn bpftime_agent_backend_construct(data: *const c_char) -> i32;
    pub fn bpftime_agent_backend_destroy();
    pub fn bpftime_agent_backend_init_handlers(failed: *mut i32) -> i32;
    pub fn bpftime_agent_backend_refresh_handlers(data: *const c_char, failed: *mut i32) -> i32;
    pub fn bpftime_agent_backend_detach() -> i32;
    pub fn bpftime_agent_backend_attach_new() -> i32;
    pub fn bpftime_agent_backend_attach_result(failed: i32);
    pub fn bpftime_agent_backend_reset_syscall();
    pub fn bpftime_agent_backend_stop_syscall();
    pub fn bpftime_agent_backend_syscall_exec();
    pub fn bpftime_agent_backend_set_suppressed(suppressed: bool);
    pub fn bpftime_agent_backend_alive_add() -> bool;
    pub fn bpftime_agent_backend_alive_remove();
    pub fn bpftime_agent_backend_shm_initialized() -> bool;
    pub fn bpftime_agent_backend_epoch() -> u64;
    #[cfg(target_os = "macos")]
    pub fn bpftime_agent_backend_shm_name() -> *const c_char;
    pub fn bpftime_agent_backend_log(level: i32, message: *const u8);
    #[cfg(target_os = "linux")]
    pub fn bpftime_agent_backend_ipc_error(step: i32, error: i32);
}

pub const RTLD_NEXT: *mut core::ffi::c_void = -1isize as *mut core::ffi::c_void;
pub const RTLD_NOW: i32 = 2;
pub const RTLD_NOLOAD: i32 = 4;
