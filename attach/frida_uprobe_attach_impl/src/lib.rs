// SPDX-License-Identifier: MIT
#![no_std]
use bpftime_runtime::{
    bpftime_config, register_attach, return_if, with_attach_writer, Attach, AttachGuard, Bss,
    Callback, Dispatch, Points, ATTACH_UPROBE, UPROBE_TYPES,
};
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
#[path = "darwin.rs"]
mod platform;
#[cfg(target_os = "linux")]
use bpftime_attach_common::uprobe as platform;
pub use platform::{is_module_mapped, parse};
#[allow(unsafe_code)]
mod entry;
use bpftime_attach_common::Addr as Ptr;
#[cfg(target_os = "macos")]
use core::ffi::CStr;
use core::ptr::{null_mut, NonNull};
use entry::Object;
const OVERRIDE: i32 = UPROBE_TYPES[2];

#[derive(Default)]
struct Hooks {
    listeners: [Option<Object>; 2],
    replacement: Option<entry::Handle>,
}
pub struct Manager {
    tracer: Option<Object>,
    gum: Object,
    points: Points<Hooks>,
}

// Decision: single uninitialized ELF .bss slot for the process-wide Frida
// manager; initialized once in register() and torn down by Attach::destroy so no
// static constructor or heap wrapper is emitted.
struct Frida(Bss<Option<Manager>>);
static MANAGER: Frida = Frida(Bss::new(None));

#[allow(unsafe_code)]
impl Frida {
    fn get(&self) -> Option<&Manager> {
        unsafe { (*self.0 .0.get()).as_ref() }
    }
}

#[allow(unsafe_code)]
impl Attach for Frida {
    #[cfg(target_os = "macos")]
    fn parse(&self, arg: &CStr) -> Result<usize, i32> {
        platform::parse(arg)
    }
    #[cfg(target_os = "macos")]
    fn is_mapped(&self, module: &CStr) -> bool {
        platform::is_module_mapped(module)
    }
    fn attach(&self, g: &mut AttachGuard, cb: Callback, pc: usize, ty: i32) -> Result<i32, i32> {
        self.get().ok_or(-22)?.arm(g, pc as Ptr, ty, cb)
    }
    fn detach(&self, g: &mut AttachGuard, id: i32) -> i32 {
        self.get().map_or(-2, |m| m.disarm(g, id))
    }
    fn destroy(&self, g: &mut AttachGuard, close: bool) {
        return_if!(!close);
        if let Some(mut m) = unsafe { (*self.0 .0.get()).take() } {
            m.clear_all(g);
        }
    }
    fn flags(&self) -> u8 {
        ATTACH_UPROBE
    }
    fn uprobe(&self, arg: Option<u32>) -> Option<u64> {
        entry::uprobe(arg)
    }
    fn stack(&self, frames: &mut [u64]) -> Option<i32> {
        self.get().map(|m| m.stack(frames) as i32)
    }
}

#[export_name = "bpftime_frida_uprobe_register"]
#[allow(unsafe_code)]
pub extern "C" fn register(ctx: Ptr) -> i32 {
    let slot = unsafe { &mut *MANAGER.0 .0.get() };
    return_if!(slot.is_some(), -17);
    let manager = Manager::new(unsafe { (*bpftime_config()).enable_frida_fuzzy_backtracer });
    // Probe PROCMAP_QUERY before late attachment can leak ENOTTY.
    #[cfg(target_os = "linux")]
    unsafe {
        entry::gum_memory_query_protection(register as *const () as Ptr, &mut 0);
        #[cfg(target_arch = "aarch64")]
        entry::gum_module_registry_obtain();
    }
    *slot = Some(manager);
    let rc = register_attach(ctx, &UPROBE_TYPES, &MANAGER);
    if rc < 0 {
        *slot = None;
    }
    rc
}

#[allow(unsafe_code)]
impl Manager {
    fn arm(&self, g: &mut AttachGuard, addr: Ptr, ty: i32, cb: Callback) -> Result<i32, i32> {
        return_if!(addr.is_null(), Err(-22));
        return_if!(
            !UPROBE_TYPES.contains(&ty),
            Err(if cfg!(target_os = "macos") { -45 } else { -95 })
        );
        self.points
            .attach(g, (addr as usize, 0), ty, cb, |h, d, prev| {
                if let Some(p) = prev {
                    return_if!((p >= OVERRIDE) != (ty >= OVERRIDE), (-17, false));
                    return_if!(ty >= OVERRIDE, (0, false));
                }
                (h.arm(self.gum.0, d, addr, ty), false)
            })
    }
    fn disarm(&self, g: &mut AttachGuard, id: i32) -> i32 {
        self.points.detach(g, id, |h, ty, last| {
            h.disarm(self.gum.0, (!last).then_some(ty));
            0
        })
    }
    pub fn attach(&mut self, addr: Ptr, ty: i32, cb: Callback) -> Result<i32, i32> {
        with_attach_writer(|g| self.arm(g, addr, ty, cb)).unwrap_or(Err(-16))
    }
    pub fn detach(&mut self, id: i32) -> Result<(), i32> {
        let rc = with_attach_writer(|g| self.disarm(g, id)).unwrap_or(-16);
        (rc == 0).then_some(()).ok_or(rc)
    }
    pub fn detach_address(&mut self, addr: Ptr) -> Result<(), i32> {
        with_attach_writer(|g| unsafe {
            self.points
                .clear(g, Some(addr as usize), |h| h.disarm(self.gum.0, None))
        })
        .unwrap_or(Err(-16))
    }
    fn clear_all(&mut self, g: &mut AttachGuard) {
        let _ = unsafe { self.points.clear(g, None, |h| h.disarm(self.gum.0, None)) };
        if unsafe { entry::gum_interceptor_flush(self.gum.0) } != 0 {
            unsafe { self.points.reclaim(g) };
        }
    }
}
#[allow(unsafe_code)]
impl Drop for Manager {
    fn drop(&mut self) {
        let _ = with_attach_writer(|g| self.clear_all(g));
    }
}
