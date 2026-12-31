#![deny(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::expect_used))]
//! NVIDIA host runtime. The loader, mailbox and maps share native Rust types.
mod device;
mod elf;
mod ffi;
mod hooks;
mod mailbox;
mod maps;
mod ptx;
mod runtime;

pub use ffi::register;
pub use maps::poll_ringbuf;
pub use ptx::{cuobjdump, set_late_ptx};
pub use runtime::factory as bpftime_cuda_factory;

use bpftime_runtime::Addr;
pub(crate) fn unpoison<T>(result: std::sync::LockResult<T>) -> T {
    result.unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(all(test, native))]
mod native;

#[cfg(test)]
#[path = "tests/hooks.rs"]
mod hooks_tests;

pub fn bpftime_cuda_run(name: &std::ffi::CStr, dims: &[i32; 7]) -> i32 {
    use bpftime_runtime::*;
    let ctx = create_context();
    return_if!(ctx.is_null(), 1);
    let _owner = core::mem::DropGuard::new(ctx, |ctx| _ = close_context(ctx));
    // The context owns both the registered backend and its handlers.
    return_if!(runtime::factory(ctx) < 0 || ctx_run(ctx, 0, -1) < 0, 1);
    let ran = runtime::read_symbol(0, |r, _| {
        let probe = r.probes.values().find(|p| p.program.as_c_str() == name)?;
        return_if!(dims[0] <= 0, None);
        let arch = ptx::arch();
        let elf = ffi::compile_cubin(&ptx::direct(&probe.words, &arch)?, &arch, false)?;
        device::ensure_context();
        let mb = r.mailbox.as_ref().map_or(0, |c| c.device);
        ffi::Module::load(&elf, mb, &r.maps)?
            .launch_direct(c"bpf_main", dims)
            .then_some(())
    });
    i32::from(ran.is_none())
}
