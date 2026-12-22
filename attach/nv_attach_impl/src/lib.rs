//! NVIDIA host runtime. Only the runtime hooks and the loadable compiler
//! implement a C ABI. The loader, mailbox and maps share native Rust types.
mod compiler;
mod device;
mod elf;
mod gdr;
mod hooks;
mod kernel;
mod mailbox;
mod maps;
mod passes;
mod ptx;
mod runtime;

pub use compiler::{
    nv_attach_impl_compile, nv_attach_impl_create_compiler, nv_attach_impl_destroy_compiler,
    nv_attach_impl_get_compiled_program, nv_attach_impl_get_error_log, nv_attach_impl_get_info_log,
};
pub use mailbox::{
    bpftime_gpu_before_shm_unmap, bpftime_gpu_create_attach_state,
    bpftime_gpu_destroy_attach_state, bpftime_gpu_start_watcher, bpftime_gpu_stop_watcher,
    bpftime_gpu_unregister_host_memory,
};
pub use maps::{
    bpftime_gpu_map_close, bpftime_gpu_map_create, bpftime_gpu_map_delete, bpftime_gpu_map_destroy,
    bpftime_gpu_map_lookup, bpftime_gpu_map_next_key, bpftime_gpu_map_thread_count,
    bpftime_gpu_map_update, bpftime_gpu_poll_ringbuf,
};
pub use runtime::{
    bpftime_cuda_factory, bpftime_cuda_run, bpftime_gpu_instantiate_link, bpftime_gpu_is_nv_backend,
};

use std::ffi::c_char;
type Str = *const c_char;
type Addr = *mut std::ffi::c_void;

// Import the host ABI throughout. Linking the runtime into nv.o would bind
// map lookups to a private, uninitialized descriptor table after localization.
extern "C" {
    fn bpftime_log_emit(level: i32, data: *const u8, len: usize);
    fn bpftime_log_level(console: bool) -> i32;
    fn bpftime_rs_clock(id: i32) -> u64;
}
fn log(level: i32, s: &str) {
    unsafe { bpftime_log_emit(level, s.as_ptr(), s.len()) }
}

#[cfg(all(test, native))]
mod native;
