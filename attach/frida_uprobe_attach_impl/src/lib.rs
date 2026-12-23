// SPDX-License-Identifier: MIT
#![no_std]
use bpftime_runtime::{return_if, Ops, Run};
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
use core::mem::MaybeUninit;
use core::ptr::{null_mut, NonNull};
use core::sync::atomic::{
    AtomicPtr,
    Ordering::{Acquire, Release},
};
use entry::{Object, Owned};

use bpftime_attach_common::Addr as Ptr;
type Target = NonNull<Entry>;
type Bucket<T> = Option<Owned<T>>;
const OVERRIDE: u32 = 2;

const TYPES: [i32; 4] = [6, 7, 1008, 1009];
fn kind(ty: i32) -> Option<u32> {
    TYPES.iter().position(|&t| t == ty).map(|i| i as u32)
}

#[repr(C)]
struct Link {
    next: AtomicPtr<Link>,
    by_id: Bucket<Link>,
    owner: Target,
    id: i32,
    kind: u32,
    run: Run,
    data: Ptr,
}
impl Link {
    fn new(owner: Target, id: i32, kind: u32, run: Run, data: Ptr) -> Self {
        Self {
            next: AtomicPtr::default(),
            by_id: None,
            owner,
            id,
            kind,
            run,
            data,
        }
    }
}
#[repr(C)]
#[derive(Default)]
struct Entry {
    next: Bucket<Entry>,
    function: Ptr,
    listeners: [Option<Object>; 2],
    heads: [AtomicPtr<Link>; 3],
    replaced: bool,
}
pub struct Manager {
    tracer: Option<Object>, // Released before the interceptor.
    gum: Object,
    next_id: i32,
    targets: [Bucket<Entry>; 127],
    links: [Bucket<Link>; 127],
}

#[allow(unsafe_code)]
impl Entry {
    fn head(&self, kind: u32) -> &AtomicPtr<Link> {
        &self.heads[kind.min(OVERRIDE) as usize]
    }

    // Writers keep the chain live until unlink. Null selects the tail.
    fn link_slot(&self, kind: u32, stop: *mut Link) -> &AtomicPtr<Link> {
        let mut slot = self.head(kind);
        while let Some(link) = unsafe { slot.load(Acquire).as_ref() } {
            return_if!(core::ptr::eq(link, stop), slot);
            slot = &link.next;
        }
        slot
    }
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
    static mut MANAGER: MaybeUninit<Manager> = MaybeUninit::uninit();
    let m = (&raw mut MANAGER).cast::<Manager>();
    unsafe {
        let config = &*bpftime_runtime::bpftime_config();
        m.write(Manager::new(config.enable_frida_fuzzy_backtracer));
    }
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
        let rc = ops.register(ctx, &TYPES, m.cast());
        if rc < 0 {
            destroy(m.cast());
        }
        rc
    }
}

#[allow(unsafe_code)]
impl Manager {
    // Serialized writers borrow only the chain field mutably during dispatch.
    fn target(&mut self, addr: Ptr) -> &mut Bucket<Entry> {
        let mut slot = &mut self.targets[addr as usize % self.targets.len()];
        while let Some(e) = slot.as_mut().filter(|e| e.function != addr) {
            slot = unsafe { &mut (*e.0.as_ptr()).next };
        }
        slot
    }

    fn remove_link(&mut self, id: i32) -> Result<Owned<Link>, i32> {
        let mut slot = &mut self.links[id as usize % self.links.len()];
        while let Some(cb) = slot.as_mut().filter(|cb| cb.id != id) {
            slot = unsafe { &mut (*cb.0.as_ptr()).by_id };
        }
        let mut cb = slot.take().ok_or(-2)?;
        *slot = unsafe { cb.0.as_mut() }.by_id.take();
        Ok(cb)
    }

    /// # Safety
    /// Keep the hookable function, callback and data live through detach and
    /// the last call. Serialize writes and quiesce callbacks before removal or drop.
    pub unsafe fn attach(&mut self, addr: Ptr, ty: i32, run: Run, data: Ptr) -> Result<i32, i32> {
        let id = self.next_id.checked_add(1).ok_or(-12)?;
        self.next_id = id;
        return_if!(addr.is_null(), Err(-22));
        let kind = kind(ty).ok_or(if cfg!(target_os = "macos") { -45 } else { -95 })?;
        let k = kind.min(OVERRIDE);
        let gum = self.gum.0;
        let slot = self.target(addr);
        let mut fresh = None;
        let e = match slot {
            Some(e) if k == OVERRIDE || e.replaced => return Err(-17),
            Some(e) => e,
            None => fresh.insert(Owned::new(Entry {
                function: addr,
                ..Entry::default()
            })?),
        };
        let owner = e.0;
        let mut cb = Owned::new(Link::new(owner, id, kind, run, data))?;
        if k == OVERRIDE || e.listeners[k as usize].is_none() {
            unsafe { entry::arm(gum, owner, addr, k) }?;
        }
        if fresh.is_some() {
            *slot = fresh;
        }
        // Fresh ids go at the bucket head.
        let index = &mut self.links[id as usize % self.links.len()];
        let node = cb.0.as_ptr();
        unsafe { cb.0.as_mut() }.by_id = index.take();
        *index = Some(cb);
        let e = unsafe { owner.as_ref() };
        e.link_slot(kind, null_mut()).store(node, Release);
        Ok(id)
    }

    pub fn detach(&mut self, id: i32) -> Result<(), i32> {
        let link = self.remove_link(id)?;
        let e = unsafe { link.owner.as_ref() };
        let next = link.next.load(Acquire);
        e.link_slot(link.kind, link.0.as_ptr()).store(next, Release);
        if e.heads.iter().all(|h| h.load(Acquire).is_null()) {
            self.remove_target(e.function)?.disarm(self.gum.0);
        }
        link.release();
        Ok(())
    }

    fn remove_target(&mut self, addr: Ptr) -> Result<Owned<Entry>, i32> {
        let slot = self.target(addr);
        let mut e = slot.take().ok_or(-2)?;
        *slot = unsafe { e.0.as_mut() }.next.take();
        Ok(e)
    }

    pub fn detach_address(&mut self, addr: Ptr) -> Result<(), i32> {
        let e = self.remove_target(addr)?;
        let heads = e.heads.each_ref().map(|h| h.load(Acquire));
        e.disarm(self.gum.0);
        for mut cb in heads {
            while let Some(link) = unsafe { cb.as_ref() } {
                let link = self.remove_link(link.id)?;
                cb = link.next.load(Acquire);
                link.release();
            }
        }
        Ok(())
    }
}

#[test]
fn replacement_uses_the_override_slot() {
    let replacement = kind(1009).unwrap();
    assert_ne!(replacement, OVERRIDE);
    assert_eq!(replacement.min(OVERRIDE), kind(1008).unwrap());
}
