//! NVIDIA host runtime. The loader, mailbox and maps share native Rust types.
// Each handle is constructed only after a successful acquisition.
macro_rules! release_handle {
    ($(#[$attr:meta])* $vis:vis $name:ident: $ty:ty, $release:ident) => {
        $vis struct $name { $vis raw: $ty }
        $(#[$attr])*
        impl Drop for $name {
            fn drop(&mut self) {
                extern "C" { fn $release(handle: $ty) -> i32; }
                unsafe { $release(self.raw) };
            }
        }
    };
}

// Keep paired releases local to acquisitions, including early returns.
struct OnDrop<F: FnMut()>(F);

impl<F: FnMut()> Drop for OnDrop<F> {
    fn drop(&mut self) {
        (self.0)()
    }
}

mod device;
mod elf;
mod ffi;
mod gdr;
mod hooks;
mod mailbox;
mod maps;
mod module;
mod passes;
mod ptx;
mod runtime;

pub use maps::poll_ringbuf;
pub use ptx::set_late_ptx;

use bpftime_runtime::{install_device_hooks, DeviceHooks, MapOps};

// Map-only static consumers link with -u bpftime_nv_init to pull this slot.
// Ordinary unit tests link without the CUDA driver.
#[cfg(any(not(test), native))]
#[allow(unsafe_code)]
#[used]
#[export_name = "bpftime_nv_init"]
#[cfg_attr(target_os = "linux", link_section = ".init_array.00102")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_init_func")]
static REGISTER: extern "C" fn() = {
    extern "C" fn init() {
        register();
    }
    init
};

#[allow(unsafe_code)]
pub fn register() -> bool {
    // SAFETY: the static callbacks pair map and mailbox creation with their own teardown.
    unsafe { install_device_hooks(&HOOKS) }
}

static HOOKS: DeviceHooks = DeviceHooks {
    maps: MapOps {
        alloc: None,
        free: None,
        lookup: Some(maps::lookup),
        update: Some(maps::update),
        delete: Some(maps::delete),
        next: Some(maps::next_key),
    },
    create: maps::create,
    destroy: maps::destroy,
    threads: maps::thread_count,
    before_unmap: mailbox::before_unmap,
    types: &[8, 9],
};

use bpftime_attach_common::{Addr, Str};
use std::{ffi::OsStr, os::unix::ffi::OsStrExt, path::PathBuf};

#[allow(unsafe_code)]
fn log(level: i32, s: &str) {
    unsafe { bpftime_runtime::log_emit(level, s.as_bytes()) }
}

#[cfg(all(test, native))]
mod native;

extern "C" {
    fn mkdtemp(template: *mut u8) -> *mut u8;
}

#[allow(unsafe_code)]
fn temp() -> Option<PathBuf> {
    let mut template = *b"/tmp/bpftime-fatbin-work.XXXXXX\0";
    bpftime_runtime::return_if!(unsafe { mkdtemp(template.as_mut_ptr()) }.is_null(), None);
    Some(OsStr::from_bytes(&template[..template.len() - 1]).into())
}

pub use runtime::factory as bpftime_cuda_factory;

pub fn bpftime_cuda_run(name: &std::ffi::CStr, dims: &[i32; 7]) -> i32 {
    use bpftime_runtime::*;
    let ctx = bpftime_attach_ctx_create();
    return_if!(ctx.is_null(), 1);
    let _owner = OnDrop(|| {
        close_context(ctx);
    });
    // The context owns both the registered backend and its handlers.
    return_if!(runtime::factory(ctx) < 0, 1);
    return_if!(ctx_run(ctx, 0, -1) < 0, 1);
    let ran = runtime::read_symbol(0, |r, _| {
        let probe = r
            .pipeline
            .probes
            .values()
            .find(|p| p.program.as_c_str() == name)?;
        return_if!(dims[0] <= 0, None);
        let arch = ptx::arch();
        let elf = passes::compile_cubin(&passes::direct(&probe.words, &arch)?, &arch, false)?;
        device::ensure_context();
        module::Module::load(&elf, r.mailbox, &r.maps)?
            .launch_direct(c"bpf_main", dims)
            .then_some(())
    });
    i32::from(ran.is_none())
}
