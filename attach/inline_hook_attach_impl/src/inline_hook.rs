// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Linux userspace probes. The runtime borrows the callback until detach succeeds.
use bpftime_attach_common::{register_helpers, uprobe, Addr};
use bpftime_runtime::{
    bpftime_callback_state, enter_callback, return_if, some_or_return, Dispatch, Ops, Override,
    Points, Register, Run, UPROBE_TYPES as TYPES,
};
use core::{mem::replace, mem::size_of_val, ptr};
use verihook::{AttachResult, Context, Handler, Hook, HookConfig, IH_LIVE, IH_QUIESCENT};
const ENTRY: i32 = 6;
const LEAVE: i32 = 7;

const OPS: Ops = Ops {
    attach: Some(attach),
    detach: Some(detach),
    parse: Some(uprobe::bpftime_uprobe_parse),
    free: None,
    mapped: Some(uprobe::bpftime_uprobe_mapped),
    destroy: None,
    signal: false,
    helpers: Some(helpers),
    stack: Some(stack),
};

/// # Safety
/// Register once with a live attachment context.
pub unsafe fn register(ctx: Addr) -> i32 {
    OPS.install(ctx, &TYPES, ctx, Some(|| {}))
}

// Only the context writer updates patches. A disabled patch and its
// dispatcher remain addressable until the caller proves page quiescence.
#[derive(Default)]
struct Patch {
    hook: Option<Hook<Patch, Dispatch>>,
    fault: i32,
}
impl Handler<Dispatch> for Patch {
    fn on_entry(c: &mut Context, site: &'static Dispatch) {
        dispatch::<ENTRY>(c, site);
    }
    fn on_leave(c: &mut Context, site: &'static Dispatch) {
        dispatch::<LEAVE>(c, site);
    }
}
static PATCHES: Points<Patch> = Points::new();
type Res = AttachResult<Patch, Dispatch>;

fn arm(p: &mut Patch, first: bool, leave: bool, open: impl Fn(HookConfig) -> Res) -> (i32, bool) {
    return_if!(p.fault < 0, (p.fault, true));
    if let Some(h) = &p.hook {
        return_if!(!first && !leave, (0, true));
        let r = h.set_leave(leave);
        let r = if first && r.is_ok() { h.enable() } else { r };
        return (r.err().unwrap_or(0), true);
    }
    let mut cfg = HookConfig::default();
    (cfg.entry, cfg.leave, cfg.flags) = (true, leave, IH_LIVE);
    let mut res = open(cfg);
    if matches!(res, Err((None, -95)))
        && bpftime_runtime::env(c"BPFTIME_INLINE_HOOK_QUIESCENT", |v| v == Some(b"1"))
    {
        cfg.flags = IH_QUIESCENT;
        res = open(cfg);
    }
    // Failed RX restoration leaves a disabled native site for quiescent recovery.
    (p.hook, p.fault) = res.map_or_else(|(h, rc)| (h, rc), |h| (Some(h), 0));
    (p.fault, p.hook.is_some())
}
unsafe extern "C" fn attach(_: Addr, run: Run, ctx: Addr, pc: Addr, kind: i32) -> i32 {
    return_if!(pc.is_null() || !TYPES.contains(&kind), -22);
    let arm = |p: &mut Patch, calls: &Dispatch, prev: Option<i32>| {
        // `calls` stays pinned in `PATCHES` until `reclaim_quiescent` succeeds.
        arm(p, prev.is_none(), kind == LEAVE, |cfg| {
            Hook::attach(pc as usize, &*ptr::from_ref(calls), cfg)
        })
    };
    match PATCHES.attach((pc, 0), kind, (run, ctx), arm) {
        Ok(id) | Err(id) => id,
    }
}
fn disarm(p: &mut Patch, kind: i32, last: bool) -> i32 {
    let Some(h) = &p.hook else { return 0 };
    return_if!(last, h.detach().err().unwrap_or(0));
    return_if!(kind == LEAVE, h.set_leave(false).err().unwrap_or(0));
    0
}
extern "C" fn detach(_: Addr, id: i32) -> i32 {
    unsafe { PATCHES.detach(id, disarm) }
}
/// # Safety
/// Exclude control operations and all affected execution, including pending returns.
pub unsafe fn reclaim_quiescent() -> i32 {
    PATCHES.reclaim(|p| {
        let Err((h, rc)) = some_or_return!(p.hook.take(), 0).reclaim_quiescent() else {
            return 0;
        };
        p.hook = Some(h);
        rc
    })
}

// bpftime_pt_regs.h. Synthesize Linux user selectors and EL0t mode.
#[cfg(target_arch = "x86_64")]
fn registers(c: &Context, _: bool) -> [u64; 21] {
    let (g, a) = (&c.gpr, &c.args);
    [
        g[15], g[14], g[13], g[12], g[6], g[1], g[11], g[10], a[5], a[4], c.retval, a[3], a[2],
        a[1], a[0], 0, c.ip, 0x33, c.flags, c.sp, 0x2b,
    ]
}
#[cfg(target_arch = "aarch64")]
fn registers(c: &Context, leave: bool) -> [u64; 34] {
    let mut r = [0; 34];
    r[0] = if leave { c.retval } else { c.args[0] };
    r[1..8].copy_from_slice(&c.args[1..]);
    r[8..31].copy_from_slice(&c.gpr[8..31]);
    r[31..].copy_from_slice(&[c.sp, c.ip, c.flags & !0xf]);
    r
}

fn dispatch<const KIND: i32>(c: &mut Context, site: &Dispatch) {
    let state = some_or_return!(enter_callback());
    let (ip, ctx, mut result) = (c.ip as usize, ptr::from_ref(c).cast(), None);
    let cb = Override::capture(&mut result);
    unsafe {
        let saved = replace(&mut (*state).cpu_context, ctx);
        site.invoke(state, || registers(c, KIND == LEAVE), KIND, ip, cb);
        ((*state).cpu_context, (*state).depth) = (saved, 0);
    }
    if let Some(value) = result {
        c.set_override(value);
    }
}

fn current<'a>() -> Option<&'a Context> {
    let p = bpftime_callback_state();
    unsafe { p.as_ref()?.cpu_context.cast::<Context>().as_ref() }
}

// At entry and after the callee's epilogue, rbp/x29 is the caller's FP.
fn walk_stack(c: &Context, frames: &mut [u64], read: impl Fn(u64, &mut [u64]) -> bool) -> i32 {
    let cap = frames.len();
    let [ip, rest @ ..] = frames else { return 0 };
    *ip = c.ip;
    return_if!(rest.is_empty() || c.sp == 0, 1);
    // On leave the callee has already consumed its return address.
    let saved = verihook::saved_return_pc() as u64;
    #[cfg(target_arch = "x86_64")]
    let (mut fp, mut pc) = {
        let (sp, mut ret) = (c.sp, [saved]);
        return_if!(saved == 0 && (sp & 7 != 0 || !read(sp, &mut ret)), 1);
        (c.gpr[6], ret[0])
    };
    #[cfg(target_arch = "aarch64")]
    let (mut fp, mut pc) = (c.gpr[29], if saved == 0 { c.gpr[30] } else { saved });
    // A tail call can leave another pending return stub even in the saved PC.
    let (mut cursor, mut min_sp, mut n) = (usize::MAX, c.sp as usize, 1);
    for frame in rest {
        pc = verihook::resolve_return_pc(pc as usize, min_sp, &mut cursor) as u64;
        pc = verihook::strip_pac(pc);
        return_if!(pc == 0, n as i32);
        (*frame, n) = (pc, n + 1);
        let mut record = [0; 2];
        let valid = fp >= c.sp && fp.is_multiple_of(16);
        return_if!(n == cap || !valid || !read(fp, &mut record), n as i32);
        min_sp = (fp as usize).saturating_add(1);
        pc = record[1];
        fp = if record[0] > fp { record[0] } else { 0 };
    }
    n as i32
}

unsafe extern "C" fn stack(_: Addr, frames: *mut u64, cap: usize) -> i32 {
    let c = some_or_return!(current(), 0);
    return_if!(frames.is_null() || c.ip == 0, 0);
    let out = core::slice::from_raw_parts_mut(frames, cap.min(127));
    // In unchecked benchmark builds probe() can be a plain memcpy. Never
    // feed it a host address derived from a potentially omitted frame pointer.
    walk_stack(c, out, |addr, words| {
        let dst = words.as_mut_ptr() as usize;
        !matches!(option_env!("BPFTIME_CHECK_READ"), Some("0"))
            && bpftime_runtime::probe(dst, size_of_val(words), addr as usize) == 0
    })
}

extern "C" fn helper<const ID: u32>(_: u64, a: u64, b: u64, _: u64, _: u64) -> u64 {
    const INVALID: u64 = -22i64 as u64;
    let c = some_or_return!(current(), INVALID);
    const ARGS: u64 = if cfg!(target_arch = "x86_64") { 6 } else { 8 };
    let (out, value) = match ID {
        186 => return c.retval,
        183 if a < ARGS && b != 0 => (b, c.args[a as usize]),
        184 if a != 0 => (a, c.retval),
        _ => return INVALID,
    };
    unsafe { (out as *mut u64).write_unaligned(value) };
    0
}

extern "C" fn helpers(_: Addr, reg: Register, ctx: Addr) -> i32 {
    unsafe { register_helpers(reg, ctx, [helper::<183>, helper::<184>, helper::<186>]) }
}

#[cfg(all(test, feature = "native-tests"))]
#[path = "../tests/live_test.rs"]
mod live;
