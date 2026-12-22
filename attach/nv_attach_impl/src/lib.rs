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

use std::ffi::c_char;
type Str = *const c_char;
type Addr = *mut ();
extern "C" {
    fn bpftime_log_emit(level: i32, data: *const u8, len: usize);
}
fn log(level: i32, s: &str) {
    unsafe { bpftime_log_emit(level, s.as_ptr(), s.len()) }
}

#[cfg(all(test, native))]
mod native;
