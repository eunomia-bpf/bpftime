//! NVIDIA host runtime. The loader, mailbox and maps share native Rust types.
#![no_std]
#![deny(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::expect_used))]

#[cfg(test)]
#[macro_use]
extern crate std;

mod device;
mod elf;
mod ffi;
mod hooks;
mod mailbox;
mod maps;
mod runtime;

pub use ffi::register;
pub use maps::poll_ringbuf;
pub use runtime::factory as bpftime_cuda_factory;

use bpftime_runtime::Addr;
use core::ffi::CStr;

#[cfg(all(test, native))]
#[path = "tests/native.rs"]
mod native;

#[cfg(test)]
#[path = "tests/hooks.rs"]
mod hooks_tests;

pub fn bpftime_cuda_run<Compile, Cubin>(name: &CStr, dims: &[i32; 7], compile: Compile) -> i32
where
    Compile: FnOnce(&[u64], u32) -> Option<Cubin>,
    Cubin: AsRef<[u8]>,
{
    use bpftime_runtime::*;
    let ctx = create_context();
    return_if!(ctx.is_null(), 1);
    let _owner = core::mem::DropGuard::new(ctx, |ctx| _ = close_context(ctx));
    // The context owns both the registered backend and its handlers.
    return_if!(runtime::factory(ctx) < 0 || ctx_run(ctx, 0, -1) < 0, 1);
    let ran = runtime::read_symbol(0, |r, _| {
        let probe = r.probes.values().find(|probe| *probe.program == name)?;
        return_if!(dims[0] <= 0, None);
        let cubin = compile(&probe.words, runtime::sm_arch())?;
        device::ensure_context();
        let mb = r.mailbox.as_ref().map_or(0, |context| context.device);
        ffi::Module::load(cubin.as_ref(), mb, &r.maps)?
            .launch_direct(c"bpf_main", dims)
            .then_some(())
    });
    i32::from(ran.is_none())
}
