//! NVIDIA host runtime. Only the runtime hooks and the loadable compiler
//! implement a C ABI. The loader, mailbox and maps share native Rust types.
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

fn log(level: i32, s: &str) {
    unsafe { bpftime_runtime::log_emit(level, s.as_bytes()) }
}

#[cfg(all(test, native))]
mod native;
