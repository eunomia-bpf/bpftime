// SPDX-License-Identifier: MIT
#![no_std]
use bpftime_runtime::{bpftime_config, return_if, Bss, Dispatch, Ops, Points, Run, UPROBE_TYPES};
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
#[path = "darwin.rs"]
mod platform;
#[cfg(target_os = "linux")]
use bpftime_attach_common::uprobe as platform;
pub use platform::bpftime_uprobe_parse;
#[allow(unsafe_code)]
mod entry;
use bpftime_attach_common::Addr as Ptr;
use core::mem::MaybeUninit;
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
// manager; initialized once in register() and torn down by Ops::destroy so no
// static constructor or heap wrapper is emitted.
static MANAGER: Bss<MaybeUninit<Manager>> = Bss::new(MaybeUninit::uninit());

/// # Safety
/// Register once with a live attachment context.
#[export_name = "bpftime_frida_uprobe_register"]
#[allow(unsafe_code)]
pub unsafe extern "C" fn register(ctx: Ptr) -> i32 {
    unsafe extern "C" fn arm(m: Ptr, run: Run, data: Ptr, addr: Ptr, ty: i32) -> i32 {
        unsafe { (*m.cast::<Manager>()).attach(addr, ty, run, data) }.unwrap_or_else(|e| e)
    }
    unsafe extern "C" fn detach(m: Ptr, id: i32) -> i32 {
        unsafe { (*m.cast::<Manager>()).detach(id).err().unwrap_or(0) }
    }
    unsafe extern "C" fn destroy(m: Ptr) {
        unsafe { m.cast::<Manager>().drop_in_place() };
    }

    let manager = Manager::new(unsafe { (*bpftime_config()).enable_frida_fuzzy_backtracer });
    #[cfg(target_os = "linux")]
    unsafe {
        // Probe PROCMAP_QUERY before late attachment can leak ENOTTY.
        extern "C" {
            fn gum_memory_query_protection(address: Ptr, protection: &mut i32) -> i32;
            #[cfg(target_arch = "aarch64")]
            fn gum_module_registry_obtain() -> Ptr;
        }
        gum_memory_query_protection(ctx, &mut 0);
        #[cfg(target_arch = "aarch64")]
        gum_module_registry_obtain();
    }

    let m = MANAGER.0.get().cast::<Manager>();
    let ops = Ops {
        attach: Some(arm),
        detach: Some(detach),
        parse: Some(bpftime_uprobe_parse),
        mapped: Some(platform::bpftime_uprobe_mapped),
        destroy: Some(destroy),
        helpers: Some(entry::helpers),
        stack: Some(entry::stack),
        ..Ops::default()
    };
    unsafe { ops.install(ctx, &UPROBE_TYPES, m.cast(), Some(|| m.write(manager))) }
}

#[allow(unsafe_code)]
impl Manager {
    /// # Safety
    /// Serialize updates and keep the function, callback and data live through
    /// detach. Exclude other callers during detach_address and drop.
    pub unsafe fn attach(&mut self, addr: Ptr, ty: i32, run: Run, data: Ptr) -> Result<i32, i32> {
        return_if!(addr.is_null(), Err(-22));
        let unsupported = if cfg!(target_os = "macos") { -45 } else { -95 };
        return_if!(!UPROBE_TYPES.contains(&ty), Err(unsupported));
        let arm = |h: &mut Hooks, d: &Dispatch, previous: Option<i32>| {
            if let Some(prev) = previous {
                return_if!((prev >= OVERRIDE) != (ty >= OVERRIDE), (-17, false));
                return_if!(ty >= OVERRIDE, (0, false));
            }
            (h.arm(self.gum.0, d, addr, ty), false)
        };
        unsafe { self.points.attach((addr, 0), ty, (run, data), arm) }
    }
    pub fn detach(&mut self, id: i32) -> Result<(), i32> {
        let disarm = |h: &mut Hooks, ty, last: bool| {
            h.disarm(self.gum.0, (!last).then_some(ty));
            0
        };
        let rc = unsafe { self.points.detach(id, disarm) };
        (rc == 0).then_some(()).ok_or(rc)
    }
    pub fn detach_address(&mut self, addr: Ptr) -> Result<(), i32> {
        let gum = self.gum.0;
        unsafe { self.points.clear(Some(addr), |h| h.disarm(gum, None)) }
    }
}
#[allow(unsafe_code)]
impl Drop for Manager {
    fn drop(&mut self) {
        unsafe {
            let _ = self.points.clear(None, |h| h.disarm(self.gum.0, None));
            if entry::gum_interceptor_flush(self.gum.0) != 0 {
                self.points.reclaim(|_| 0);
            }
        }
    }
}
