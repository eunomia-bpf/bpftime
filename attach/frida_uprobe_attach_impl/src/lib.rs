// SPDX-License-Identifier: MIT
#![no_std]
use bpftime_runtime::{return_if, Dispatch, Ops, Points, Run};
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod darwin;
#[cfg(target_os = "linux")]
use bpftime_attach_common::uprobe as platform;
#[cfg(target_os = "macos")]
use darwin as platform;
pub use platform::bpftime_uprobe_parse;
#[allow(unsafe_code)]
mod entry;
use bpftime_attach_common::Addr as Ptr;
use core::mem::MaybeUninit;
use core::ptr::{null_mut, NonNull};
use entry::Object;
type Target = entry::Handle;
const TYPES: [i32; 4] = [6, 7, 1008, 1009];
const OVERRIDE: i32 = 1008;

#[derive(Default)]
struct Hooks {
    listeners: [Option<Object>; 2],
    replacement: Ptr,
}
pub struct Manager {
    tracer: Option<Object>,
    gum: Object,
    points: Points<Hooks>,
}

/// # Safety
/// Register once with a live, exclusive attachment context.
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
    let manager =
        unsafe { Manager::new((*bpftime_runtime::bpftime_config()).enable_frida_fuzzy_backtracer) };
    static mut MANAGER: MaybeUninit<Manager> = MaybeUninit::uninit();
    let m = (&raw mut MANAGER).cast::<Manager>();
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
    let ops = Ops {
        attach: Some(arm),
        detach: Some(detach),
        parse: Some(bpftime_uprobe_parse),
        free: Some(bpftime_attach_base::release),
        mapped: Some(platform::bpftime_uprobe_mapped),
        destroy: Some(destroy),
        signal: false,
        helpers: Some(entry::helpers),
        stack: Some(entry::stack),
    };
    unsafe {
        let rc = ops.register_grouped(ctx, &TYPES, m.cast());
        if rc == 0 {
            m.write(manager);
        }
        rc
    }
}

#[allow(unsafe_code)]
impl Manager {
    /// # Safety
    /// Serialize updates and keep the function, callback and data live through
    /// detach. Exclude other callers during detach_address and drop.
    pub unsafe fn attach(&mut self, addr: Ptr, ty: i32, run: Run, data: Ptr) -> Result<i32, i32> {
        return_if!(addr.is_null(), Err(-22));
        return_if!(
            !TYPES.contains(&ty),
            Err(if cfg!(target_os = "macos") { -45 } else { -95 })
        );
        let gum = self.gum.0;
        let arm = |h: &mut Hooks, d: &Dispatch, first: bool| {
            let replaced = !h.replacement.is_null();
            return_if!(!first && (ty >= OVERRIDE) != replaced, -17);
            return_if!(replaced, 0);
            let target = NonNull::from(d).cast();
            h.arm(gum, target, addr, ty)
        };
        unsafe { self.points.attach((addr, 0), ty, (run, data), arm) }
    }
    pub fn detach(&mut self, id: i32) -> Result<(), i32> {
        let disarm = |h: &mut Hooks, _, last: bool| {
            if last {
                h.disarm(self.gum.0)
            }
            0
        };
        let rc = unsafe { self.points.detach(id, disarm) };
        (rc == 0).then_some(()).ok_or(rc)
    }
    pub fn detach_address(&mut self, addr: Ptr) -> Result<(), i32> {
        unsafe { self.points.clear(Some(addr), |h| h.disarm(self.gum.0)) }
    }
}
#[allow(unsafe_code)]
impl Drop for Manager {
    fn drop(&mut self) {
        unsafe {
            let _ = self.points.clear(None, |h| h.disarm(self.gum.0));
            if entry::gum_interceptor_flush(self.gum.0) != 0 {
                self.points.reclaim(|_| 0);
            }
        }
    }
}
