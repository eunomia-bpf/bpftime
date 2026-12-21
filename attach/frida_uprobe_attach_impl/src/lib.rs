// SPDX-License-Identifier: MIT
#![no_std]
#[cfg(target_os = "macos")]
mod darwin;
mod entry;
use core::ffi::{c_char, c_void};
use core::ptr::{addr_of_mut, null_mut};
use core::sync::atomic::AtomicPtr;
use core::sync::atomic::Ordering::{Acquire, Release};

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}
type Node = *mut Link;
type Target = *mut Entry;
type State = *mut Manager;
type Ptr = *mut c_void;
type Str = *const c_char;
type Addr = Ptr;
include!("../../src/ops.rs");
const OVERRIDE: u32 = 2;

mod probe {
    #![forbid(unsafe_code)]
    use super::{Acquire, AtomicPtr, Entry, Link, Node, OVERRIDE};

    // uprobe_attach_types.hpp: only the unified interface wraps UREPLACE.
    pub fn kind(ty: i32, unified: bool) -> Option<u32> {
        match ty {
            6 => Some(0),
            7 => Some(1),
            1008 => Some(OVERRIDE),
            1009 if unified => Some(3),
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
    destroy: Option<unsafe extern "C" fn(Ptr)>,
}
#[repr(C)]
struct Entry {
    next: Target,
    function: Ptr,
    listeners: [Ptr; 2],
    heads: [AtomicPtr<Link>; 3],
    replaced: bool,
}
#[repr(C)]
struct Manager {
    gum: Ptr,
    tracer: Ptr,
    targets: [Target; 127],
    links: [Node; 127],
}

// Shared layouts must match frida_entry.h.
const PTR_SIZE: usize = core::mem::size_of::<Ptr>();
const _: () = assert!(core::mem::size_of::<Manager>() == 256 * PTR_SIZE);
const _: () = assert!(core::mem::offset_of!(Manager, gum) == 0);
const _: () = assert!(core::mem::offset_of!(Manager, tracer) == PTR_SIZE);
const _: () = assert!(core::mem::offset_of!(Manager, targets) == 2 * PTR_SIZE);
const _: () = assert!(core::mem::offset_of!(Manager, links) == 129 * PTR_SIZE);

extern "C" {
    fn gum_interceptor_get_current_invocation() -> Ptr;
    fn gum_invocation_context_get_nth_argument(ctx: Ptr, n: u32) -> Ptr;
    fn gum_invocation_context_get_return_value(ctx: Ptr) -> Ptr;
}

unsafe fn target(m: State, addr: Ptr) -> *mut Target {
    let buckets = &mut (*m).targets;
    let mut p: *mut Target = &mut buckets[addr as usize % buckets.len()];
    while !(*p).is_null() && (**p).function != addr {
        p = addr_of_mut!((**p).next);
    }
    p
}

unsafe fn by_id(m: State, id: i32) -> *mut Node {
    let buckets = &mut (*m).links;
    let mut p: *mut Node = &mut buckets[id as usize % buckets.len()];
    while !(*p).is_null() && (**p).id != id {
        p = addr_of_mut!((**p).by_id);
    }
    p
}

#[no_mangle]
unsafe extern "C" fn bpftime_frida_uprobe_register(ctx: Ptr) -> i32 {
    extern "C" {
        fn bpftime_fuzzy_backtracer() -> bool;
        fn bpftime_uprobe_parse(p: Ptr, name: Str, out: *mut Ptr) -> i32;
        fn bpftime_uprobe_mapped(p: Ptr, name: Str) -> bool;
    }
    static mut MANAGER: Manager = unsafe { core::mem::zeroed() };
    let m = &raw mut MANAGER;
    entry::frida_init(m, bpftime_fuzzy_backtracer());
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
        attach: frida_arm,
        detach: frida_detach_id,
        parse: bpftime_uprobe_parse,
        free: release,
        mapped: Some(bpftime_uprobe_mapped),
        destroy: entry::frida_destroy,
        signal: false,
        helpers: Some(frida_helpers),
        stack: Some(entry::frida_stack),
    };
    let rc = ops.register(ctx, &[6, 7, 1008, 1009], m.cast());
    if rc < 0 {
        entry::frida_destroy(m.cast());
    }
    rc
}

unsafe extern "C" fn frida_arm(m: Ptr, run: Run, data: Ptr, addr: Ptr, ty: i32) -> i32 {
    static mut NEXT: i32 = 0;
    if NEXT == i32::MAX {
        return -12;
    }
    NEXT += 1;
    frida_attach(m.cast(), addr, ty, true, NEXT, run, data, None)
}

#[no_mangle]
unsafe extern "C" fn frida_attach(
    m: State,
    addr: Ptr,
    ty: i32,
    unified: bool,
    id: i32,
    run: Run,
    data: Ptr,
    destroy: Option<unsafe extern "C" fn(Ptr)>,
) -> i32 {
    if addr.is_null() {
        return -22;
    }
    let Some(kind) = probe::kind(ty, unified) else {
        return if cfg!(target_os = "macos") { -45 } else { -95 };
    };
    let k = kind.min(OVERRIDE);
    let slot = target(m, addr);
    let armed = match (*slot).as_ref() {
        Some(e) if k == OVERRIDE || e.replaced => return -17,
        Some(e) => e.listeners.get(k as usize).is_some_and(|l| !l.is_null()),
        None => false,
    };
    let cb = entry::_frida_g_try_malloc0(core::mem::size_of::<Link>()).cast::<Link>();
    if cb.is_null() {
        return -12;
    }
    if !armed {
        let rc = entry::arm(m, slot, addr, k);
        if rc != 0 {
            entry::_frida_g_free(cb.cast());
            return if matches!(rc, -12 | -17) { rc } else { -22 };
        }
    }
    let slot_id = by_id(m, id);
    cb.write(Link {
        next: AtomicPtr::new(null_mut()),
        by_id: *slot_id,
        owner: *slot,
        id,
        kind,
        run,
        data,
        destroy,
    });
    *slot_id = cb;
    let mut p = probe::head(&*(*cb).owner, (*cb).kind);
    while let Some(link) = p.load(Acquire).as_ref() {
        p = &link.next;
    }
    p.store(cb, Release);
    id
}

#[no_mangle]
unsafe extern "C" fn frida_detach_id(m: Ptr, id: i32) -> i32 {
    let m = m.cast::<Manager>();
    let slot = by_id(m, id);
    let Some(link) = (*slot).as_ref() else {
        return -2;
    };
    let e = link.owner;
    let mut p = probe::head(&*e, link.kind);
    let cb = slot.replace(link.by_id);
    loop {
        let cur = p.load(Acquire);
        if cur == cb {
            break;
        }
        p = &(*cur).next;
    }
    p.store(link.next.load(Acquire), Release);
    if (*e).heads.iter().all(|h| h.load(Acquire).is_null()) {
        let slot = target(m, (*e).function);
        *slot = (*e).next;
        entry::disarm(m, e);
    }
    entry::release(cb);
    0
}

#[no_mangle]
unsafe extern "C" fn frida_detach_address(m: State, addr: Ptr) -> i32 {
    let slot = target(m, addr);
    let Some(e) = (*slot).as_ref() else { return -2 };
    let heads = e.heads.each_ref().map(|h| h.load(Acquire));
    entry::disarm(m, slot.replace(e.next));
    for mut cb in heads {
        while !cb.is_null() {
            let link = by_id(m, (*cb).id);
            *link = (*cb).by_id;
            let next = (*cb).next.load(Acquire);
            entry::release(cb);
            cb = next;
        }
    }
    0
}

unsafe fn clear(m: State) {
    // Disarm every hook before invoking any callback destructor.
    for slot in &mut (*m).targets {
        while let Some(e) = slot.as_ref() {
            entry::disarm(m, core::mem::replace(slot, e.next));
        }
    }
    for slot in &mut (*m).links {
        while let Some(cb) = slot.as_ref() {
            entry::release(core::mem::replace(slot, cb.by_id));
        }
    }
}

unsafe extern "C" fn arg(_: u64, n: u64, out: u64, _: u64, _: u64) -> u64 {
    let ctx = gum_interceptor_get_current_invocation();
    if ctx.is_null() {
        return -22i64 as u64;
    }
    *(out as *mut u64) = gum_invocation_context_get_nth_argument(ctx, n as u32) as u64;
    0
}

unsafe extern "C" fn ret<const STORE: bool>(_: u64, out: u64, _: u64, _: u64, _: u64) -> u64 {
    let ctx = gum_interceptor_get_current_invocation();
    if ctx.is_null() {
        let code = if cfg!(target_os = "macos") { -102 } else { -95 };
        return code as u64;
    }
    let value = gum_invocation_context_get_return_value(ctx) as u64;
    if !STORE {
        return value;
    }
    *(out as *mut u64) = value;
    0
}

#[no_mangle]
unsafe extern "C" fn frida_helpers(_: Ptr, reg: Register, ctx: Ptr) -> i32 {
    register_helpers(reg, ctx, [arg, ret::<true>, ret::<false>])
}

#[test]
fn replace_is_unified_only() {
    assert_eq!(probe::kind(1009, false), None);
    assert_eq!(probe::kind(1009, true), Some(3));
}
