// SPDX-License-Identifier: MIT
#![no_std]
use bpftime_attach_common::{self as common, Addr as Ptr};
use bpftime_runtime::{bpftime_config, return_if, Dispatch, Ops, Points, Run, UPROBE_TYPES};
use core::mem::{self, MaybeUninit};
use core::ptr::{null, null_mut, NonNull};
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
#[path = "darwin.rs"]
mod platform;
#[cfg(target_os = "linux")]
use bpftime_attach_common::uprobe as platform;
#[cfg(target_arch = "x86_64")]
pub use entry::padded_ret;
pub use platform::bpftime_uprobe_parse;
#[allow(unsafe_code)]
mod entry;
use entry::Object;
const LEAVE: i32 = UPROBE_TYPES[1];
const OVERRIDE: i32 = UPROBE_TYPES[2];
const ENOTSUP: i32 = if cfg!(target_os = "macos") { -45 } else { -95 };

#[derive(Default)]
struct Hooks([Option<Object>; 2], Option<entry::Handle>);
pub struct Manager(Option<Object>, Object, Points<Hooks>);

// Decision: single uninitialized ELF .bss slot for the process-wide Frida
// manager; initialized once in register() and torn down by Ops::destroy so no
// static constructor or heap wrapper is emitted.
static mut MANAGER: MaybeUninit<Manager> = MaybeUninit::uninit();

const OPS: Ops = Ops {
    attach: Some(Manager::c_attach),
    detach: Some(Manager::c_detach),
    parse: Some(bpftime_uprobe_parse),
    free: None,
    mapped: Some(platform::bpftime_uprobe_mapped),
    destroy: Some(Manager::c_destroy),
    signal: false,
    helpers: Some(entry::helpers),
    stack: Some(Manager::c_stack),
};

/// # Safety
/// Register once with a live attachment context.
#[export_name = "bpftime_frida_uprobe_register"]
#[allow(unsafe_code)]
pub unsafe extern "C" fn register(ctx: Ptr) -> i32 {
    let m = (&raw mut MANAGER).cast::<Manager>();
    unsafe {
        let manager = Manager::new((*bpftime_config()).enable_frida_fuzzy_backtracer);
        // Probe PROCMAP_QUERY before late attachment can leak ENOTTY.
        #[cfg(target_os = "linux")]
        let _ = entry::gum_memory_query_protection(ctx, &mut 0);
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        entry::gum_module_registry_obtain();
        OPS.install(ctx, &UPROBE_TYPES, m.cast(), Some(|| m.write(manager)))
    }
}

#[allow(unsafe_code)]
impl Manager {
    /// # Safety
    /// `m` must point to a live `Manager`; caller keeps `addr`, `run`, and `data` valid.
    unsafe extern "C" fn c_attach(m: Ptr, run: Run, data: Ptr, addr: Ptr, ty: i32) -> i32 {
        unsafe { (*m.cast::<Self>()).attach(addr, ty, run, data) }.unwrap_or_else(|e| e)
    }
    /// # Safety
    /// `m` must point to a live `Manager`.
    unsafe extern "C" fn c_detach(m: Ptr, id: i32) -> i32 {
        unsafe { (*m.cast::<Self>()).detach(id).err().unwrap_or(0) }
    }
    /// # Safety
    /// `m` must point to an initialized `Manager` slot torn down at most once.
    unsafe extern "C" fn c_destroy(m: Ptr) {
        unsafe { m.cast::<Self>().drop_in_place() };
    }
    /// # Safety
    /// `m` must point to a live `Manager` and `frames` to `cap` writable `u64` entries.
    unsafe extern "C" fn c_stack(m: Ptr, frames: *mut u64, cap: usize) -> i32 {
        return_if!(frames.is_null() || cap == 0, 0);
        unsafe { (*m.cast::<Self>()).stack(core::slice::from_raw_parts_mut(frames, cap)) as i32 }
    }
    /// # Safety
    /// Serialize updates and keep the function, callback and data live through
    /// detach. Exclude other callers during detach_address and drop.
    pub unsafe fn attach(&mut self, addr: Ptr, ty: i32, run: Run, data: Ptr) -> Result<i32, i32> {
        return_if!(addr.is_null(), Err(-22));
        return_if!(!UPROBE_TYPES.contains(&ty), Err(ENOTSUP));
        unsafe {
            let arm = |h: &mut Hooks, d: &Dispatch, prev: Option<i32>| match prev {
                Some(p) if (p >= OVERRIDE) != (ty >= OVERRIDE) => (-17, false),
                Some(_) if ty >= OVERRIDE => (0, false),
                _ => (h.arm(self.1 .0, d, addr, ty), false),
            };
            self.2.attach((addr, 0), ty, (run, data), arm)
        }
    }
    pub fn detach(&mut self, id: i32) -> Result<(), i32> {
        let disarm = |h: &mut Hooks, t, last: bool| h.disarm(self.1 .0, (!last).then_some(t));
        let rc = unsafe { self.2.detach(id, disarm) };
        (rc == 0).then_some(()).ok_or(rc)
    }
    pub fn detach_address(&mut self, addr: Ptr) -> Result<(), i32> {
        unsafe { self.2.clear(Some(addr), |h| _ = h.disarm(self.1 .0, None)) }
    }
}
#[allow(unsafe_code)]
impl Drop for Manager {
    fn drop(&mut self) {
        unsafe {
            let _ = self.2.clear(None, |h| _ = h.disarm(self.1 .0, None));
            let _ = (entry::gum_interceptor_flush(self.1 .0) != 0).then(|| self.2.reclaim(|_| 0));
        }
    }
}
