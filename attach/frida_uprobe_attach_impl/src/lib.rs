// SPDX-License-Identifier: MIT
#![no_std]
#[cfg(target_os = "macos")]
mod darwin;
#[cfg(target_os = "linux")]
use bpftime_attach_common::uprobe as platform;
#[cfg(target_os = "macos")]
use darwin as platform;
pub use platform::bpftime_uprobe_parse;
#[cfg(target_os = "linux")]
pub use platform::{bpftime_local_symbol, bpftime_uprobe_path};
mod entry;
use core::ptr::{null_mut, NonNull};
use core::sync::atomic::{
    AtomicPtr,
    Ordering::{Acquire, Release},
};

extern crate bpftime_attach_base;
type Node = *mut Link;
type Target = *mut Entry;
type Ptr = *mut core::ffi::c_void;
#[cfg(target_os = "macos")]
type Str = *const core::ffi::c_char;
type Addr = Ptr;
include!("../../common/ops.rs");
const OVERRIDE: u32 = 2;

mod probe {
    #![forbid(unsafe_code)]
    use super::{Acquire, AtomicPtr, Entry, Link, Node, OVERRIDE};

    pub fn kind(ty: i32) -> Option<u32> {
        match ty {
            6 => Some(0),
            7 => Some(1),
            1008 => Some(OVERRIDE),
            1009 => Some(3),
            _ => None,
        }
    }

    pub fn head(e: &Entry, k: u32) -> &AtomicPtr<Link> {
        &e.heads[k.min(OVERRIDE) as usize]
    }

    pub fn route(e: &Entry, k: u32) -> (Node, usize) {
        let addr = e.function as usize;
        let ip = if k == OVERRIDE { 0 } else { addr };
        (head(e, k).load(Acquire), ip)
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
impl Manager {
    fn target(&mut self, addr: Ptr) -> &mut Target {
        let mut slot = &mut self.targets[addr as usize % self.targets.len()];
        unsafe {
            while !slot.is_null() && (**slot).function != addr {
                slot = &mut (**slot).next;
            }
        }
        slot
    }

    fn by_id(&mut self, id: i32) -> &mut Node {
        let mut slot = &mut self.links[id as usize % self.links.len()];
        unsafe {
            while !slot.is_null() && (**slot).id != id {
                slot = &mut (**slot).by_id;
            }
        }
        slot
    }
}

// A non-null stop must belong to this list. Null selects the tail for insertion.
unsafe fn link_slot(e: &Entry, kind: u32, stop: Node) -> &AtomicPtr<Link> {
    let mut slot = probe::head(e, kind);
    loop {
        let current = slot.load(Acquire);
        if current == stop {
            return slot;
        }
        slot = &(*current).next;
    }
}

/// # Safety
/// Register once with a live, exclusive attachment context.
#[export_name = "bpftime_frida_uprobe_register"]
pub unsafe extern "C" fn register(ctx: Ptr) -> i32 {
    static mut MANAGER: core::mem::MaybeUninit<Manager> = core::mem::MaybeUninit::uninit();
    let m = (&raw mut MANAGER).cast::<Manager>();
    m.write(Manager::new(
        (*bpftime_runtime::bpftime_config()).enable_frida_fuzzy_backtracer,
    ));
    #[cfg(target_os = "linux")]
    {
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
        free: Some(release),
        mapped: Some(platform::bpftime_uprobe_mapped),
        destroy: Some(destroy),
        signal: false,
        helpers: Some(helpers),
        stack: Some(entry::stack),
    };
    let rc = ops.register(ctx, &[6, 7, 1008, 1009], m.cast());
    if rc < 0 {
        m.drop_in_place();
    }
    rc
}

unsafe extern "C" fn arm(m: Ptr, run: Run, data: Ptr, addr: Ptr, ty: i32) -> i32 {
    (*m.cast::<Manager>())
        .attach(addr, ty, run, data)
        .unwrap_or_else(|e| e)
}

unsafe extern "C" fn detach(m: Ptr, id: i32) -> i32 {
    (*m.cast::<Manager>()).detach(id).err().unwrap_or(0)
}

unsafe extern "C" fn destroy(m: Ptr) {
    m.cast::<Manager>().drop_in_place();
}

impl Manager {
    /// # Safety
    /// The address must be hookable. Keep the function, callback and data
    /// valid through the last invocation and detach.
    /// Serialize changes and quiesce racing callbacks before removal or drop.
    pub unsafe fn attach(&mut self, addr: Ptr, ty: i32, run: Run, data: Ptr) -> Result<i32, i32> {
        let id = self.next_id.checked_add(1).ok_or(-12)?;
        self.next_id = id;
        if addr.is_null() {
            return Err(-22);
        }
        let kind = probe::kind(ty).ok_or(if cfg!(target_os = "macos") { -45 } else { -95 })?;
        let k = kind.min(OVERRIDE);
        let gum = self.gum;
        let slot = self.target(addr);
        let armed = match slot.as_ref() {
            Some(e) if k == OVERRIDE || e.replaced => return Err(-17),
            Some(e) => !e.listeners[k as usize].is_null(),
            None => false,
        };
        let cb = entry::alloc::<Link>()?.as_ptr();
        if !armed {
            let rc = entry::arm(gum, slot, addr, k);
            if rc != 0 {
                entry::_frida_g_free(cb.cast());
                return Err(if matches!(rc, -12 | -17) { rc } else { -22 });
            }
        }
        let owner = *slot;
        // Fresh ids can be inserted directly at the bucket head.
        let index = &mut self.links[id as usize % self.links.len()];
        cb.write(Link {
            next: AtomicPtr::default(),
            by_id: *index,
            owner,
            id,
            kind,
            run,
            data,
        });
        *index = cb;
        link_slot(&*owner, kind, null_mut()).store(cb, Release);
        Ok(id)
    }

    pub fn detach(&mut self, id: i32) -> Result<(), i32> {
        let slot = self.by_id(id);
        // Both indices own the same live links until unlink completes.
        unsafe {
            let link = slot.as_ref().ok_or(-2)?;
            let e = link.owner;
            let cb = core::mem::replace(slot, link.by_id);
            link_slot(&*e, link.kind, cb).store(link.next.load(Acquire), Release);
            if (*e).heads.iter().all(|h| h.load(Acquire).is_null()) {
                *self.target((*e).function) = (*e).next;
                entry::disarm(self.gum, e);
            }
            entry::release(cb);
        }
        Ok(())
    }

    pub fn detach_address(&mut self, addr: Ptr) -> Result<(), i32> {
        let slot = self.target(addr);
        // Remove the target before freeing any of its callback chains.
        unsafe {
            let e = slot.as_ref().ok_or(-2)?;
            let heads = e.heads.each_ref().map(|h| h.load(Acquire));
            let target = core::mem::replace(slot, e.next);
            entry::disarm(self.gum, target);
            for mut cb in heads {
                while let Some(link) = cb.as_ref() {
                    *self.by_id(link.id) = link.by_id;
                    let next = link.next.load(Acquire);
                    entry::release(cb);
                    cb = next;
                }
            }
        }
        Ok(())
    }
}

unsafe extern "C" fn helper<const ID: u32>(_: u64, arg: u64, out: u64, _: u64, _: u64) -> u64 {
    let Some(ctx) = gum_interceptor_get_current_invocation() else {
        return match ID {
            183 => -22,
            _ if cfg!(target_os = "macos") => -102,
            _ => -95,
        } as u64;
    };
    let (dst, value) = match ID {
        183 => (out, nth(ctx, arg as u32)),
        184 => (arg, gum_invocation_context_get_return_value(ctx)),
        _ => return gum_invocation_context_get_return_value(ctx) as u64,
    };
    (dst as *mut u64).write_unaligned(value as u64);
    0
}

unsafe extern "C" fn helpers(_: Ptr, reg: Register, ctx: Ptr) -> i32 {
    register_helpers(reg, ctx, [helper::<183>, helper::<184>, helper::<186>])
}

#[test]
fn replacement_uses_the_override_slot() {
    let kind = probe::kind(1009).unwrap();
    assert_ne!(kind, OVERRIDE);
    assert_eq!(kind.min(OVERRIDE), probe::kind(1008).unwrap());
}
