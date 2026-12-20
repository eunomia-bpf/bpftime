// SPDX-License-Identifier: MIT
#![no_std]
use core::ffi::{c_char, c_void};
use core::ptr::{addr_of_mut, null_mut};
use core::sync::atomic::AtomicPtr;
use core::sync::atomic::Ordering::{Acquire, Release};

type Node = *mut Link;
type Target = *mut Entry;
type State = *mut Manager;
type Log = extern "C" fn(Str);
type Ptr = *mut c_void;
type Str = *const c_char;
type Helper = unsafe extern "C" fn(u64, u64, u64, u64, u64) -> u64;
const OVERRIDE: u32 = 2;

mod probe {
    #![forbid(unsafe_code)]
    use super::{Acquire, Entry, Node, OVERRIDE};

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

    pub fn route(e: &Entry, k: u32) -> (Node, usize) {
        let addr = e.function as usize;
        let ip = if k == OVERRIDE { 0 } else { addr };
        (e.heads[k.min(OVERRIDE) as usize].load(Acquire), ip)
    }

    pub fn failure(addr: usize, kind: u32, err: i32, log: super::Log) -> i32 {
        let (code, reason) = match err {
            -17 => (err, "conflicting probe or replacement"),
            -12 => (err, "cannot allocate listener"),
            -1 => (-22, "invalid instruction"),
            -2 => (-22, "wrong signature (try a larger noinline wrapper)"),
            -3 => (-22, "already attached"),
            -4 => (-22, "policy violation"),
            -5 => (-22, "wrong type"),
            _ => (-22, "unknown error"),
        };
        let names = ["uprobe", "uretprobe", "uprobe_override"];
        let name = names[kind.min(OVERRIDE) as usize];
        let mut buf = [0u8; 128];
        let hex = (0..usize::BITS / 4)
            .rev()
            .map(|i| b"0123456789abcdef"[(addr >> (4 * i)) & 15]);
        let prefix = name.bytes().chain(" at 0x".bytes());
        let suffix = ": ".bytes().chain(reason.bytes());
        for (out, byte) in buf.iter_mut().zip(prefix.chain(hex).chain(suffix)) {
            *out = byte;
        }
        log(buf.as_ptr().cast());
        code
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

extern "C" {
    fn frida_arm(m: State, slot: *mut Target, addr: Ptr, kind: u32) -> i32;
    fn frida_disarm(m: State, entry: Target);
    fn frida_release(cb: Node);
    fn frida_backtrace(tracer: Ptr, frames: *mut u64, limit: usize) -> usize;
    fn gum_interceptor_get_current_invocation() -> Ptr;
    fn gum_invocation_context_get_nth_argument(ctx: Ptr, n: u32) -> Ptr;
    fn gum_invocation_context_get_return_value(ctx: Ptr) -> Ptr;
}

unsafe fn target(m: State, addr: Ptr) -> *mut Target {
    let mut p = addr_of_mut!((*m).targets[addr as usize % 127]);
    while !(*p).is_null() && (**p).function != addr {
        p = addr_of_mut!((**p).next);
    }
    p
}

unsafe fn by_id(m: State, id: i32) -> *mut Node {
    let mut p = addr_of_mut!((*m).links[id as usize % 127]);
    while !(*p).is_null() && (**p).id != id {
        p = addr_of_mut!((**p).by_id);
    }
    p
}

#[no_mangle]
unsafe extern "C" fn frida_prepare(
    m: State,
    addr: Ptr,
    ty: i32,
    unified: bool,
    cb: Node,
    log: Log,
) -> i32 {
    if addr.is_null() {
        log(c"Unable to attach uprobes to address 0".as_ptr());
        return -22;
    }
    let Some(kind) = probe::kind(ty, unified) else {
        return if cfg!(target_os = "macos") { -45 } else { -95 };
    };
    (*cb).kind = kind;
    let k = kind.min(OVERRIDE);
    let slot = target(m, addr);
    let err = match (*slot).as_ref() {
        Some(e) if k == OVERRIDE || e.replaced => -17,
        Some(e) if !e.listeners[k as usize].is_null() => 0,
        _ => frida_arm(m, slot, addr, k),
    };
    if err != 0 {
        return probe::failure(addr as usize, k, err, log);
    }
    (*cb).owner = *slot;
    0
}

#[no_mangle]
unsafe extern "C" fn frida_bind(m: State, cb: Node, id: i32) -> i32 {
    (*cb).id = id;
    *by_id(m, id) = cb;
    let kind = (*cb).kind.min(OVERRIDE);
    let mut p = &(*(*cb).owner).heads[kind as usize];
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
    let slot = by_id(m, id);
    let Some(link) = (*slot).as_ref() else {
        return -2;
    };
    let cb = slot.replace(link.by_id);
    let e = link.owner;
    let heads = &(*e).heads;
    let mut p = &heads[link.kind.min(OVERRIDE) as usize];
    loop {
        let cur = p.load(Acquire);
        if cur == cb {
            break;
        }
        p = &(*cur).next;
    }
    p.store(link.next.load(Acquire), Release);
    if heads.iter().all(|h| h.load(Acquire).is_null()) {
        let slot = target(m, (*e).function);
        *slot = (*e).next;
        frida_disarm(m, e);
    }
    frida_release(cb);
    0
}

#[no_mangle]
unsafe extern "C" fn frida_detach_address(m: State, addr: Ptr) -> i32 {
    let slot = target(m, addr);
    let Some(e) = (*slot).as_ref() else { return -2 };
    let heads = e.heads.each_ref().map(|h| h.load(Acquire));
    frida_disarm(m, slot.replace(e.next));
    for mut cb in heads {
        while !cb.is_null() {
            *by_id(m, (*cb).id) = (*cb).by_id;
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
    frames: [u64; 0],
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
