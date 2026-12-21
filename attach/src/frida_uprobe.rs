// SPDX-License-Identifier: MIT
use core::ffi::{c_char, c_void};
use core::ptr::{addr_of_mut, null_mut};
use core::sync::atomic::AtomicPtr;
use core::sync::atomic::Ordering::{Acquire, Release};

type Node = *mut Link;
type Target = *mut Entry;
type State = *mut Manager;
type Ptr = *mut c_void;
type Str = *const c_char;
type Helper = unsafe extern "C" fn(u64, u64, u64, u64, u64) -> u64;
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

    pub fn head(e: &Entry, k: u32) -> Option<&AtomicPtr<Link>> {
        e.heads.get(k.min(OVERRIDE) as usize)
    }

    pub fn route(e: &Entry, k: u32) -> (Node, usize) {
        let addr = e.function as usize;
        let ip = if k == OVERRIDE { 0 } else { addr };
        (
            head(e, k).map_or(core::ptr::null_mut(), |h| h.load(Acquire)),
            ip,
        )
    }
}

// C owns Gum objects and TLS. The adapter owns the callback after the Link
// prefix. Only published links are reachable from the two intrusive lists.
#[repr(C)]
struct Link {
    next: AtomicPtr<Link>,
    by_id: Node,
    owner: Target,
    id: i32,
    kind: u32,
    invoke: unsafe extern "C" fn(Node, Ptr),
    destroy: unsafe extern "C" fn(Node),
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

// Keep these layout checks in sync with frida_entry.c.
const PTR_SIZE: usize = core::mem::size_of::<Ptr>();
const FRAME_OFFSET: usize =
    core::mem::size_of::<usize>().next_multiple_of(core::mem::align_of::<u64>());

const _: () = assert!(core::mem::size_of::<Entry>() == 8 * PTR_SIZE);
const _: () = assert!(core::mem::offset_of!(Entry, next) == 0);
const _: () = assert!(core::mem::offset_of!(Entry, function) == PTR_SIZE);
const _: () = assert!(core::mem::offset_of!(Entry, listeners) == 2 * PTR_SIZE);
const _: () = assert!(core::mem::offset_of!(Entry, heads) == 4 * PTR_SIZE);
const _: () = assert!(core::mem::offset_of!(Entry, replaced) == 7 * PTR_SIZE);

const _: () = assert!(core::mem::size_of::<Link>() == 5 * PTR_SIZE + 8);
const _: () = assert!(core::mem::offset_of!(Link, next) == 0);
const _: () = assert!(core::mem::offset_of!(Link, by_id) == PTR_SIZE);
const _: () = assert!(core::mem::offset_of!(Link, owner) == 2 * PTR_SIZE);
const _: () = assert!(core::mem::offset_of!(Link, id) == 3 * PTR_SIZE);
const _: () = assert!(core::mem::offset_of!(Link, kind) == 3 * PTR_SIZE + 4);
const _: () = assert!(core::mem::offset_of!(Link, invoke) == 3 * PTR_SIZE + 8);
const _: () = assert!(core::mem::offset_of!(Link, destroy) == 4 * PTR_SIZE + 8);

const _: () = assert!(core::mem::size_of::<Manager>() == 256 * PTR_SIZE);
const _: () = assert!(core::mem::offset_of!(Manager, gum) == 0);
const _: () = assert!(core::mem::offset_of!(Manager, tracer) == PTR_SIZE);
const _: () = assert!(core::mem::offset_of!(Manager, targets) == 2 * PTR_SIZE);
const _: () = assert!(core::mem::offset_of!(Manager, links) == 129 * PTR_SIZE);

const _: () = assert!(core::mem::size_of::<Walk>() == FRAME_OFFSET + 127 * 8);
const _: () = assert!(core::mem::offset_of!(Walk, count) == 0);
const _: () = assert!(core::mem::offset_of!(Walk, frames) == FRAME_OFFSET);

extern "C" {
    fn frida_arm(m: State, slot: *mut Target, addr: Ptr, kind: u32) -> i32;
    fn frida_disarm(m: State, entry: Target);
    fn frida_release(cb: Node);
    fn frida_backtrace(tracer: Ptr, frames: *mut u64, limit: usize) -> usize;
    fn gum_interceptor_get_current_invocation() -> Ptr;
    fn gum_invocation_context_get_nth_argument(ctx: Ptr, n: u32) -> Ptr;
    fn gum_invocation_context_get_return_value(ctx: Ptr) -> Ptr;
}

unsafe fn target(m: State, addr: Ptr) -> Option<*mut Target> {
    let buckets = &mut (*m).targets;
    let index = addr as usize % buckets.len();
    let mut p: *mut Target = buckets.get_mut(index)?;
    while !(*p).is_null() && (**p).function != addr {
        p = addr_of_mut!((**p).next);
    }
    Some(p)
}

unsafe fn by_id(m: State, id: i32) -> Option<*mut Node> {
    let buckets = &mut (*m).links;
    let index = id as usize % buckets.len();
    let mut p: *mut Node = buckets.get_mut(index)?;
    while !(*p).is_null() && (**p).id != id {
        p = addr_of_mut!((**p).by_id);
    }
    Some(p)
}

#[no_mangle]
unsafe extern "C" fn frida_prepare(m: State, addr: Ptr, ty: i32, unified: bool, cb: Node) -> i32 {
    if addr.is_null() {
        return -22;
    }
    let Some(kind) = probe::kind(ty, unified) else {
        return if cfg!(target_os = "macos") { -45 } else { -95 };
    };
    (*cb).kind = kind;
    let k = kind.min(OVERRIDE);
    let Some(slot) = target(m, addr) else {
        return -22;
    };
    let err = match (*slot).as_ref() {
        Some(e) if k == OVERRIDE || e.replaced => -17,
        Some(e) if e.listeners.get(k as usize).is_some_and(|l| !l.is_null()) => 0,
        _ => frida_arm(m, slot, addr, k),
    };
    if err != 0 {
        return match err {
            -17 | -12 => err,
            _ => -22,
        };
    }
    (*cb).owner = *slot;
    0
}

#[no_mangle]
unsafe extern "C" fn frida_bind(m: State, cb: Node, id: i32) -> i32 {
    let Some(mut p) = probe::head(&*(*cb).owner, (*cb).kind) else {
        return -22;
    };
    let Some(slot) = by_id(m, id) else { return -22 };
    (*cb).id = id;
    *slot = cb;
    while let Some(link) = p.load(Acquire).as_ref() {
        p = &link.next;
    }
    p.store(cb, Release);
    id
}

#[no_mangle]
unsafe extern "C" fn frida_dispatch(e: Target, k: u32, regs: Ptr, next: *mut Node, ip: *mut usize) {
    let saved = *ip;
    let (mut cb, addr) = probe::route(&*e, k);
    while !cb.is_null() {
        // A callback can detach any link, including itself. Reload from TLS.
        *next = (*cb).next.load(Acquire);
        *ip = addr;
        ((*cb).invoke)(cb, regs);
        cb = *next;
    }
    *ip = saved;
}

#[no_mangle]
unsafe extern "C" fn frida_detach_id(m: State, id: i32) -> i32 {
    let Some(slot) = by_id(m, id) else { return -22 };
    let Some(link) = (*slot).as_ref() else {
        return -2;
    };
    let e = link.owner;
    let Some(mut p) = probe::head(&*e, link.kind) else {
        return -22;
    };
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
        let Some(slot) = target(m, (*e).function) else {
            return -22;
        };
        *slot = (*e).next;
        frida_disarm(m, e);
    }
    frida_release(cb);
    0
}

#[no_mangle]
unsafe extern "C" fn frida_detach_address(m: State, addr: Ptr) -> i32 {
    let Some(slot) = target(m, addr) else {
        return -22;
    };
    let Some(e) = (*slot).as_ref() else { return -2 };
    let heads = e.heads.each_ref().map(|h| h.load(Acquire));
    frida_disarm(m, slot.replace(e.next));
    for mut cb in heads {
        while !cb.is_null() {
            let Some(link) = by_id(m, (*cb).id) else {
                return -22;
            };
            *link = (*cb).by_id;
            let next = (*cb).next.load(Acquire);
            frida_release(cb);
            cb = next;
        }
    }
    0
}

#[no_mangle]
unsafe extern "C" fn frida_clear(m: State) {
    // Disarm every hook before invoking any callback destructor.
    for slot in &mut (*m).targets {
        while let Some(e) = slot.as_ref() {
            frida_disarm(m, core::mem::replace(slot, e.next));
        }
    }
    for slot in &mut (*m).links {
        while let Some(cb) = slot.as_ref() {
            frida_release(core::mem::replace(slot, cb.by_id));
        }
    }
}

#[repr(C)]
struct Walk {
    count: usize,
    frames: [u64; 127],
}

#[no_mangle]
unsafe extern "C" fn frida_stack(bt: Ptr, name: Str, len: usize, data: Ptr, cap: usize) -> Ptr {
    if data.is_null() || core::slice::from_raw_parts(name.cast::<u8>(), len) != b"generate_stack" {
        return null_mut();
    }
    let walk = data.cast::<Walk>();
    let n = frida_backtrace(bt, addr_of_mut!((*walk).frames).cast(), cap);
    (*walk).count = n;
    if n == 0 {
        null_mut()
    } else {
        data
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
extern "C" fn frida_helpers(ctx: Ptr, reg: extern "C" fn(Ptr, u32, Str, Helper)) {
    reg(ctx, 183, c"bpf_get_func_arg".as_ptr(), arg);
    reg(ctx, 184, c"bpf_get_func_ret_id".as_ptr(), ret::<true>);
    reg(ctx, 186, c"bpf_get_retval".as_ptr(), ret::<false>);
}

#[test]
fn replace_is_unified_only() {
    assert_eq!(probe::kind(1009, false), None);
    assert_eq!(probe::kind(1009, true), Some(3));
}
