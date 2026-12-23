// SPDX-License-Identifier: MIT
#![no_std]
use bpftime_runtime::return_if;
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod darwin;
#[cfg(target_os = "linux")]
use bpftime_attach_common::uprobe as platform;
#[cfg(target_os = "macos")]
use darwin as platform;
pub use platform::bpftime_uprobe_parse;
#[cfg(target_os = "linux")]
pub use platform::{bpftime_local_symbol, bpftime_uprobe_path};
#[allow(unsafe_code)]
mod entry;
use core::ptr::{null_mut, NonNull};
use core::sync::atomic::{
    AtomicPtr,
    Ordering::{Acquire, Release},
};

use bpftime_attach_base::{register_helpers, release};
use bpftime_attach_common::Addr as Ptr;
use bpftime_runtime::{Ops, Register, Run};
type Node = *mut Link;
type Target = *mut Entry;
const OVERRIDE: u32 = 2;

fn kind(ty: i32) -> Option<u32> {
    match ty {
        6 => Some(0),
        7 => Some(1),
        1008 => Some(OVERRIDE),
        1009 => Some(3),
        _ => None,
    }
}

#[repr(C)]
struct Link {
    next: AtomicPtr<Link>,
    by_id: Node,
    owner: Target,
    id: i32,
    kind: u32,
    run: Run,
    data: Ptr,
}
#[repr(C)]
struct Entry {
    next: Target,
    function: Ptr,
    listeners: [Ptr; 2],
    heads: [AtomicPtr<Link>; 3],
    replaced: bool,
}
pub struct Manager {
    gum: Ptr,
    tracer: Ptr,
    next_id: i32,
    targets: [Target; 127],
    links: [Node; 127],
}

extern "C" {
    fn gum_interceptor_get_current_invocation() -> Option<NonNull<entry::Invocation>>;
    #[link_name = "gum_invocation_context_get_nth_argument"]
    fn nth(ctx: NonNull<entry::Invocation>, n: u32) -> Ptr;
    fn gum_invocation_context_get_return_value(ctx: NonNull<entry::Invocation>) -> Ptr;
}

// Writers are serialized by the owner. Borrow only the chain field, never
// an entire node that dispatch may still be reading.
#[allow(unsafe_code)]
impl Manager {
    fn target(&mut self, addr: Ptr) -> &mut Target {
        let mut slot = &mut self.targets[addr as usize % self.targets.len()];
        while !slot.is_null() && unsafe { (**slot).function } != addr {
            slot = unsafe { &mut (**slot).next };
        }
        slot
    }

    fn by_id(&mut self, id: i32) -> &mut Node {
        let mut slot = &mut self.links[id as usize % self.links.len()];
        while !slot.is_null() && unsafe { (**slot).id } != id {
            slot = unsafe { &mut (**slot).by_id };
        }
        slot
    }
}

#[allow(unsafe_code)]
impl Entry {
    fn head(&self, kind: u32) -> &AtomicPtr<Link> {
        &self.heads[kind.min(OVERRIDE) as usize]
    }

    // A non-null stop must belong to this list. Null selects the tail for insertion.
    unsafe fn link_slot(&self, kind: u32, stop: Node) -> &AtomicPtr<Link> {
        let mut slot = self.head(kind);
        loop {
            let current = slot.load(Acquire);
            return_if!(current == stop, slot);
            slot = unsafe { &(*current).next };
        }
    }
}

/// # Safety
/// Register once with a live, exclusive attachment context.
#[export_name = "bpftime_frida_uprobe_register"]
#[allow(unsafe_code)]
pub unsafe extern "C" fn register(ctx: Ptr) -> i32 {
    static mut MANAGER: core::mem::MaybeUninit<Manager> = core::mem::MaybeUninit::uninit();
    let m = (&raw mut MANAGER).cast::<Manager>();
    unsafe {
        m.write(Manager::new(
            (*bpftime_runtime::bpftime_config()).enable_frida_fuzzy_backtracer,
        ))
    };
    #[cfg(target_os = "linux")]
    {
        // Probe PROCMAP_QUERY before late attachment can leak ENOTTY.
        extern "C" {
            fn gum_memory_query_protection(address: Ptr, protection: &mut i32) -> i32;
            #[cfg(target_arch = "aarch64")]
            fn gum_module_registry_obtain() -> Ptr;
        }
        unsafe { gum_memory_query_protection(ctx, &mut 0) };
        #[cfg(target_arch = "aarch64")]
        unsafe {
            gum_module_registry_obtain();
        }
    }
    let ops = Ops {
        attach: Some(arm),
        detach: Some(detach),
        parse: Some(bpftime_uprobe_parse),
        free: Some(release),
        mapped: Some(platform::bpftime_uprobe_mapped),
        destroy: Some(destroy),
        signal: false,
        helpers: Some(helpers),
        stack: Some(entry::stack),
    };
    let rc = unsafe { ops.register(ctx, &[6, 7, 1008, 1009], m.cast()) };
    if rc < 0 {
        unsafe { m.drop_in_place() };
    }
    rc
}

#[allow(unsafe_code)]
unsafe extern "C" fn arm(m: Ptr, run: Run, data: Ptr, addr: Ptr, ty: i32) -> i32 {
    unsafe { (*m.cast::<Manager>()).attach(addr, ty, run, data) }.unwrap_or_else(|e| e)
}

#[allow(unsafe_code)]
unsafe extern "C" fn detach(m: Ptr, id: i32) -> i32 {
    unsafe { (*m.cast::<Manager>()).detach(id) }
        .err()
        .unwrap_or(0)
}

#[allow(unsafe_code)]
unsafe extern "C" fn destroy(m: Ptr) {
    unsafe { m.cast::<Manager>().drop_in_place() };
}

#[allow(unsafe_code)]
impl Manager {
    /// # Safety
    /// The address must be hookable. Keep the function, callback and data
    /// valid through the last invocation and detach.
    /// Serialize changes and quiesce racing callbacks before removal or drop.
    pub unsafe fn attach(&mut self, addr: Ptr, ty: i32, run: Run, data: Ptr) -> Result<i32, i32> {
        let id = self.next_id.checked_add(1).ok_or(-12)?;
        self.next_id = id;
        return_if!(addr.is_null(), Err(-22));
        let kind = kind(ty).ok_or(if cfg!(target_os = "macos") { -45 } else { -95 })?;
        let k = kind.min(OVERRIDE);
        let gum = self.gum;
        let slot = self.target(addr);
        let armed = match unsafe { slot.as_ref() } {
            Some(e) if k == OVERRIDE || e.replaced => return Err(-17),
            Some(e) => !e.listeners[k as usize].is_null(),
            None => false,
        };
        let cb = entry::alloc::<Link>()?.as_ptr();
        let owner = if armed {
            *slot
        } else {
            unsafe { entry::arm(gum, slot, addr, k) }
                .inspect_err(|_| unsafe { entry::_frida_g_free(cb.cast()) })?
        };
        // Fresh ids can be inserted directly at the bucket head.
        let index = &mut self.links[id as usize % self.links.len()];
        unsafe {
            cb.write(Link {
                next: AtomicPtr::default(),
                by_id: *index,
                owner,
                id,
                kind,
                run,
                data,
            })
        };
        *index = cb;
        unsafe { (*owner).link_slot(kind, null_mut()) }.store(cb, Release);
        Ok(id)
    }

    pub fn detach(&mut self, id: i32) -> Result<(), i32> {
        let slot = self.by_id(id);
        // Both indices own the same live links until unlink completes.
        let link = unsafe { slot.as_ref() }.ok_or(-2)?;
        let e = unsafe { &*link.owner };
        let cb = core::mem::replace(slot, link.by_id);
        let next = link.next.load(Acquire);
        unsafe { e.link_slot(link.kind, cb) }.store(next, Release);
        if e.heads.iter().all(|h| h.load(Acquire).is_null()) {
            *self.target(e.function) = e.next;
            unsafe { entry::disarm(self.gum, link.owner) };
        }
        unsafe { entry::release(cb) };
        Ok(())
    }

    pub fn detach_address(&mut self, addr: Ptr) -> Result<(), i32> {
        let slot = self.target(addr);
        // Remove the target before freeing any of its callback chains.
        let e = unsafe { slot.as_ref() }.ok_or(-2)?;
        let heads = e.heads.each_ref().map(|h| h.load(Acquire));
        let target = core::mem::replace(slot, e.next);
        unsafe { entry::disarm(self.gum, target) };
        for mut cb in heads {
            while let Some(link) = unsafe { cb.as_ref() } {
                *self.by_id(link.id) = link.by_id;
                let next = link.next.load(Acquire);
                unsafe { entry::release(cb) };
                cb = next;
            }
        }
        Ok(())
    }
}

#[allow(unsafe_code)]
unsafe extern "C" fn helper<const ID: u32>(_: u64, arg: u64, out: u64, _: u64, _: u64) -> u64 {
    let Some(ctx) = (unsafe { gum_interceptor_get_current_invocation() }) else {
        return match ID {
            183 => -22,
            _ if cfg!(target_os = "macos") => -102,
            _ => -95,
        } as u64;
    };
    let (dst, value) = match ID {
        183 => (out, unsafe { nth(ctx, arg as u32) }),
        184 => (arg, unsafe { gum_invocation_context_get_return_value(ctx) }),
        _ => return unsafe { gum_invocation_context_get_return_value(ctx) } as u64,
    };
    unsafe { (dst as *mut u64).write_unaligned(value as u64) };
    0
}

#[allow(unsafe_code)]
unsafe extern "C" fn helpers(_: Ptr, reg: Register, ctx: Ptr) -> i32 {
    unsafe { register_helpers(reg, ctx, [helper::<183>, helper::<184>, helper::<186>]) }
}

#[test]
fn replacement_uses_the_override_slot() {
    let replacement = kind(1009).unwrap();
    assert_ne!(replacement, OVERRIDE);
    assert_eq!(replacement.min(OVERRIDE), kind(1008).unwrap());
}
