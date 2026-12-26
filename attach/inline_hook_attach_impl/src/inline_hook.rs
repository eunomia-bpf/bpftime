// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Linux userspace probes. The runtime borrows the callback until detach succeeds.
use bpftime_attach_common::{register_helpers, uprobe, Addr};
use bpftime_runtime::{
    bpftime_callback_state, enter_callback, probe, return_if, some_or_return, Dispatch, Ops,
    Override, Points, Register, Run, UPROBE_TYPES as TYPES,
};
use core::{mem, ptr};
use verihook::*;

const ENTRY: i32 = TYPES[0];
const LEAVE: i32 = TYPES[1];

/// # Safety
/// Register once with a live attachment context.
pub unsafe fn register(ctx: Addr) -> i32 {
    let ops = Ops {
        attach: Some(attach),
        detach: Some(detach),
        parse: Some(uprobe::bpftime_uprobe_parse),
        mapped: Some(uprobe::bpftime_uprobe_mapped),
        helpers: Some(helpers),
        stack: Some(stack),
        ..Ops::default()
    };
    unsafe { ops.install(ctx, &TYPES, ctx, Some(|| {})) }
}

// Only the context writer updates patches. A disabled patch and its
// dispatcher remain addressable until the caller proves page quiescence.
#[derive(Default)]
struct Patch {
    handle: *mut Site,
    fault: i32,
}
static PATCHES: Points<Patch> = Points::new();

unsafe extern "C" fn attach(_: Addr, run: Run, ctx: Addr, pc: Addr, kind: i32) -> i32 {
    return_if!(pc.is_null() || !TYPES.contains(&kind), -22);
    let leave = (kind == LEAVE).then_some(dispatch::<LEAVE> as Callback);
    let q = bpftime_runtime::env(c"BPFTIME_INLINE_HOOK_QUIESCENT", |v| v == Some(b"1"));
    unsafe {
        let arm = |p: &mut Patch, calls: &Dispatch, prev: Option<i32>| {
            return_if!(p.fault < 0, (p.fault, true));
            if !p.handle.is_null() {
                return_if!(prev.is_some() && leave.is_none(), (0, true));
                let rc = ih_set_leave(p.handle, leave);
                return_if!(prev.is_some() || rc != 0, (rc, true));
                return (ih_enable(p.handle), true);
            }
            let opts = Options {
                entry: Some(dispatch::<ENTRY>),
                leave,
                replace: None,
                user: ptr::from_ref(calls).cast_mut().cast(),
                flags: if q { IH_QUIESCENT } else { IH_LIVE },
            };
            // Failed RX restoration leaves a disabled native site for quiescent recovery.
            p.fault = ih_attach(pc, &opts, &mut p.handle);
            (p.fault, !p.handle.is_null())
        };
        PATCHES
            .attach((pc, 0), kind, (run, ctx), arm)
            .unwrap_or_else(|e| e)
    }
}
extern "C" fn detach(_: Addr, id: i32) -> i32 {
    unsafe {
        PATCHES.detach(id, |p, kind, last| {
            return_if!(last, ih_detach(p.handle));
            return_if!(kind == LEAVE, ih_set_leave(p.handle, None));
            0
        })
    }
}
/// # Safety
/// Exclude control operations and all affected execution, including pending returns.
pub unsafe fn reclaim_quiescent() -> i32 {
    unsafe { PATCHES.reclaim(|p| ih_reclaim_quiescent(p.handle)) }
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

unsafe extern "C" fn dispatch<const KIND: i32>(c: *mut Context, site: Addr) {
    let (state, mut result) = (some_or_return!(enter_callback()), None);
    unsafe {
        let saved = mem::replace(&mut (*state).cpu_context, c.cast());
        let regs = || registers(&*c, KIND == LEAVE);
        let cb = Override::capture(&mut result);
        (*site.cast::<Dispatch>()).invoke(state, regs, KIND, (*c).ip as usize, cb);
        if let Some(v) = result {
            ((*c).override_value, (*c).overridden) = (v, 1);
        }
        ((*state).cpu_context, (*state).depth) = (saved, 0);
    }
}

// Only the registered uprobe backend supplies a CPU context. Keep the
// borrow inside the synchronous callback that owns the register snapshot.
fn current<T>(read: impl FnOnce(&Context) -> T) -> Option<T> {
    unsafe {
        let state = bpftime_callback_state().as_ref()?;
        state.cpu_context.cast::<Context>().as_ref().map(read)
    }
}

unsafe extern "C" fn stack(_: Addr, frames: *mut u64, cap: usize) -> i32 {
    return_if!(frames.is_null(), 0);
    let frames = unsafe { core::slice::from_raw_parts_mut(frames, cap.min(127)) };
    current(|c| walk(c, frames)).unwrap_or(0)
}

// At entry and after the callee's epilogue, rbp/x29 is the caller's FP.
fn walk(c: &Context, frames: &mut [u64]) -> i32 {
    return_if!(c.ip == 0, 0);
    let cap = frames.len();
    let [ip, rest @ ..] = frames else { return 0 };
    *ip = c.ip;
    return_if!(rest.is_empty() || c.sp == 0, 1);

    // In unchecked benchmark builds probe() can be a plain memcpy. Never
    // feed it a host address derived from a potentially omitted frame pointer.
    let read = |a: u64, w: &mut [u64]| {
        !matches!(option_env!("BPFTIME_CHECK_READ"), Some("0"))
            && unsafe { probe(w.as_mut_ptr() as usize, mem::size_of_val(w), a as usize) } == 0
    };
    // On leave the callee has already consumed its return address.
    let saved = verihook::saved_return_pc() as u64;
    #[cfg(target_arch = "x86_64")]
    let (mut fp, mut pc) = {
        let mut ret = [saved];
        let ok = saved != 0 || c.sp.is_multiple_of(8) && read(c.sp, &mut ret);
        return_if!(!ok, 1);
        (c.gpr[6], ret[0])
    };
    #[cfg(target_arch = "aarch64")]
    let (mut fp, mut pc) = (c.gpr[29], if saved == 0 { c.gpr[30] } else { saved });
    // A tail call can leave another pending return stub even in the saved PC.
    let (mut cursor, mut min_sp, mut n) = (usize::MAX, c.sp as usize, 1);
    for frame in rest {
        pc = verihook::resolve_return_pc(pc as usize, min_sp, &mut cursor) as u64;
        #[cfg(target_arch = "aarch64")]
        // XPACLRI is a no-op on machines without pointer authentication.
        unsafe {
            core::arch::asm!("hint #7", inout("x30") pc, options(nomem, nostack, preserves_flags));
        }
        return_if!(pc == 0, n as i32);
        *frame = pc;
        n += 1;
        let mut record = [0; 2];
        let ok = n < cap && fp >= c.sp && fp.is_multiple_of(16) && read(fp, &mut record);
        return_if!(!ok, n as i32);
        min_sp = (fp as usize).saturating_add(1);
        (pc, fp) = (record[1], if record[0] > fp { record[0] } else { 0 });
    }
    n as i32
}

unsafe extern "C" fn helper<const ID: u32>(_: u64, a: u64, b: u64, _: u64, _: u64) -> u64 {
    const INVALID: u64 = -22i64 as u64;
    const ARGS: u64 = if cfg!(target_arch = "x86_64") { 6 } else { 8 };
    let (out, value) = match ID {
        186 => return current(|c| c.retval).unwrap_or(INVALID),
        183 if a < ARGS && b != 0 => (b, current(|c| c.args[a as usize])),
        184 if a != 0 => (a, current(|c| c.retval)),
        _ => return INVALID,
    };
    unsafe { (out as *mut u64).write_unaligned(some_or_return!(value, INVALID)) };
    0
}

unsafe extern "C" fn helpers(_: Addr, reg: Register, ctx: Addr) -> i32 {
    unsafe { register_helpers(reg, ctx, [helper::<183>, helper::<184>, helper::<186>]) }
}

#[cfg(all(test, feature = "native-tests"))]
#[path = "../tests/live_test.rs"]
mod live;
