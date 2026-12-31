// SPDX-License-Identifier: MIT
#![cfg_attr(not(test), deny(clippy::expect_used))]
#![no_std]
use bpftime_attach_common::UprobeRead;
use bpftime_runtime::{
    maps, register_attach_locked, return_if, some_or_return, with_attach_writer,
    with_callback_context, with_config, Addr as Ptr, Attach, AttachGuard, Bss, Callback, Dispatch,
    HelperList, Points, ATTACH_UPROBE, UPROBE_TYPES,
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
#[cfg(target_os = "macos")]
use core::ffi::CStr;
use core::ptr::{null_mut, NonNull};
use entry::{Hooks, Object};
const ENTRY: i32 = UPROBE_TYPES[0];
const LEAVE: i32 = UPROBE_TYPES[1];
const OVERRIDE: i32 = UPROBE_TYPES[2];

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
fn manager() -> Option<&'static Manager> {
    unsafe { (*MANAGER.0 .0.get()).as_ref() }
}

impl UprobeRead for Frida {
    fn read_uprobe(arg: Option<u32>) -> Option<u64> {
        entry::uprobe(arg)
    }
}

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
        manager().ok_or(-22)?.arm(g, pc as Ptr, ty, cb)
    }
    fn detach(&self, g: &mut AttachGuard, id: i32) -> i32 {
        manager().map_or(-2, |m| m.disarm(g, id))
    }
    #[allow(unsafe_code)]
    fn destroy(&self, g: &mut AttachGuard, close: bool) {
        return_if!(!close);
        if let Some(manager) = unsafe { (*self.0 .0.get()).take() } {
            let _ = manager.clear(g, None);
        }
    }
    fn flags(&self) -> u8 {
        ATTACH_UPROBE
    }
    fn helpers(&self) -> HelperList {
        Self::HELPERS
    }
    fn stack(&self, frames: &mut [u64]) -> Option<i32> {
        manager().map(|m| m.stack(frames) as i32)
    }
}

#[export_name = "bpftime_frida_uprobe_register"]
#[allow(unsafe_code)]
pub extern "C" fn register(ctx: Ptr) -> i32 {
    let fuzzy = with_config(|cfg| cfg.enable_frida_fuzzy_backtracer);
    let (status, _rollback) = with_attach_writer(|guard| {
        let slot = unsafe { &mut *MANAGER.0 .0.get() };
        return_if!(slot.is_some(), (-17, None));
        *slot = Some(Manager::new(fuzzy));
        let rc = register_attach_locked(guard, ctx, &UPROBE_TYPES, &MANAGER);
        (rc, if rc < 0 { slot.take() } else { None })
    })
    .unwrap_or((-16, None));
    status
}

impl Manager {
    fn arm(&self, g: &mut AttachGuard, addr: Ptr, ty: i32, cb: Callback) -> Result<i32, i32> {
        return_if!(addr.is_null(), Err(-22));
        let unsup = if cfg!(target_os = "macos") { -45 } else { -95 };
        return_if!(!UPROBE_TYPES.contains(&ty), Err(unsup));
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
            h.disarm(self.gum.0, (!last).then_some(ty))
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
        with_attach_writer(|g| self.clear(g, Some(addr as usize))).unwrap_or(Err(-16))
    }
}
impl Drop for Manager {
    fn drop(&mut self) {
        let _ = with_attach_writer(|g| self.clear(g, None));
    }
}
