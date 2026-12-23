// SPDX-License-Identifier: MIT
//! Linux userspace probes. The runtime borrows the callback until detach succeeds.
use bpftime_attach_base::{enter, register_helpers, release};
use bpftime_attach_common::{uprobe, Addr};
use bpftime_runtime::{
    bpftime_callback_state, return_if, some_or_return, Dispatch, Ops, Override, Points, Register,
    Run,
};
use core::mem::{replace, size_of_val};
use core::ptr;
use verihook::*;
const ENTRY: i32 = 6;
const LEAVE: i32 = 7;
const FILTER: i32 = 1008;
const REPLACE: i32 = 1009;
const TYPES: [i32; 4] = [ENTRY, LEAVE, FILTER, REPLACE];

const OPS: Ops = Ops {
    attach: Some(attach),
    detach: Some(detach),
    parse: Some(uprobe::bpftime_uprobe_parse),
    free: Some(release),
    mapped: Some(uprobe::bpftime_uprobe_mapped),
    destroy: None,
    signal: false,
    helpers: Some(helpers),
    stack: Some(stack),
};

/// # Safety
/// Register once with a live, exclusive attachment context.
#[allow(unsafe_code)]
pub unsafe fn register(ctx: Addr) -> i32 {
    OPS.register_grouped(ctx, &TYPES, ctx)
}

// Only the context writer updates patches. A disabled patch and its
// dispatcher remain addressable until the caller proves page quiescence.
#[derive(Default)]
struct Patch {
    handle: *mut Site,
    fault: i32,
}
#[allow(unsafe_code)]
static PATCHES: Points<Patch> = Points::new();

#[allow(unsafe_code)]
unsafe extern "C" fn attach(_: Addr, run: Run, ctx: Addr, pc: Addr, kind: i32) -> i32 {
    return_if!(pc.is_null() || !TYPES.contains(&kind), -22);
    let leave = (kind == LEAVE).then_some(dispatch::<LEAVE> as Callback);
    let arm = |patch: &mut Patch, calls: &Dispatch, first: bool| {
        return_if!(patch.fault < 0, patch.fault);
        let h = patch.handle;
        if !h.is_null() {
            return_if!(!first && leave.is_none(), 0);
            let rc = ih_set_leave(h, leave);
            return if first && rc == 0 { ih_enable(h) } else { rc };
        }
        let mut opts = Options {
            entry: Some(dispatch::<ENTRY>),
            leave,
            replace: None,
            user: ptr::from_ref(calls).cast_mut().cast(),
            flags: IH_LIVE,
        };
        let out = &mut patch.handle;
        let mut rc = ih_attach(pc, &opts, out);
        if rc == -95
            && out.is_null()
            && bpftime_runtime::env(c"BPFTIME_INLINE_HOOK_QUIESCENT", |v| v == Some(b"1"))
        {
            opts.flags = IH_QUIESCENT;
            rc = ih_attach(pc, &opts, out);
        }
        if !out.is_null() {
            patch.fault = rc;
        }
        rc
    };
    PATCHES
        .attach((pc, 0), kind, (run, ctx), arm)
        .unwrap_or_else(|e| e)
}
#[allow(unsafe_code)]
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
#[allow(unsafe_code)]
pub unsafe fn reclaim_quiescent() -> i32 {
    PATCHES.reclaim(|p| {
        return_if!(p.handle.is_null(), 0);
        ih_reclaim_quiescent(p.handle)
    })
}
#[allow(unsafe_code)]
unsafe extern "C" fn set_result(data: Addr, _: u64, value: u64) {
    let c = &mut *data.cast::<Context>();
    c.override_value = value;
    c.overridden = 1;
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

#[allow(unsafe_code)]
unsafe extern "C" fn dispatch<const KIND: i32>(c: *mut Context, site: Addr) {
    let Some(state) = enter() else { return };
    let saved = replace(&mut (*state).cpu_context, c.cast());
    let ip = replace(&mut (*state).ip, (*c).ip as usize);
    let cb = Override {
        set: Some(set_result),
        data: c.cast(),
    };
    let phases: &[i32] = if KIND == LEAVE {
        &[LEAVE]
    } else {
        &[ENTRY, FILTER]
    };
    let regs = || registers(&*c, KIND == LEAVE);
    (*site.cast::<Dispatch>()).invoke(state, regs, phases, [FILTER, REPLACE], cb);
    (*state).ip = ip;
    (*state).cpu_context = saved;
    (*state).depth = 0;
}

#[allow(unsafe_code)]
unsafe fn current<'a>() -> Option<&'a Context> {
    let state = bpftime_callback_state().as_ref()?;
    let context = state.cpu_context;
    return_if!(context != state.override_cb.data.cast(), None);
    context.cast::<Context>().as_ref()
}

// At entry and after the callee's epilogue, rbp/x29 is the caller's FP.
#[allow(unsafe_code)]
unsafe extern "C" fn stack(_: Addr, frames: *mut u64, cap: usize) -> i32 {
    let c = some_or_return!(current(), 0);
    return_if!(frames.is_null() || c.ip == 0, 0);
    let cap = cap.min(127);
    let frames = core::slice::from_raw_parts_mut(frames, cap);
    let [ip, rest @ ..] = frames else { return 0 };
    *ip = c.ip;
    return_if!(rest.is_empty() || c.sp == 0, 1);

    // In unchecked benchmark builds probe() can be a plain memcpy. Never
    // feed it a host address derived from a potentially omitted frame pointer.
    let read = |addr: u64, words: &mut [u64]| {
        let dst = words.as_mut_ptr() as usize;
        !matches!(option_env!("BPFTIME_CHECK_READ"), Some("0"))
            && bpftime_runtime::probe(dst, size_of_val(words), addr as usize) == 0
    };
    // On leave the callee has already consumed its return address.
    let saved = verihook::saved_return_pc() as u64;
    #[cfg(target_arch = "x86_64")]
    let (mut fp, mut pc) = {
        let (sp, mut ret) = (c.sp, [saved]);
        let aligned = sp.is_multiple_of(8);
        return_if!(saved == 0 && (!aligned || !read(sp, &mut ret)), 1);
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
        core::arch::asm!("hint #7", inout("x30") pc, options(nomem, nostack, preserves_flags));
        return_if!(pc == 0, n as i32);
        *frame = pc;
        n += 1;
        let mut record = [0; 2];
        let valid = fp >= c.sp && fp.is_multiple_of(16);
        return_if!(n == cap || !valid || !read(fp, &mut record), n as i32);
        min_sp = (fp as usize).saturating_add(1);
        pc = record[1];
        fp = if record[0] > fp { record[0] } else { 0 };
    }
    n as i32
}

#[allow(unsafe_code)]
unsafe extern "C" fn helper<const ID: u32>(_: u64, a: u64, b: u64, _: u64, _: u64) -> u64 {
    const INVALID: u64 = -22i64 as u64;
    let c = some_or_return!(current(), INVALID);
    const ARGS: u64 = if cfg!(target_arch = "x86_64") { 6 } else { 8 };
    let (out, value) = match ID {
        186 => return c.retval,
        183 if a < ARGS && b != 0 => (b, c.args[a as usize]),
        184 if a != 0 => (a, c.retval),
        _ => return INVALID,
    };
    (out as *mut u64).write_unaligned(value);
    0
}

#[allow(unsafe_code)]
unsafe extern "C" fn helpers(_: Addr, reg: Register, ctx: Addr) -> i32 {
    register_helpers(reg, ctx, [helper::<183>, helper::<184>, helper::<186>])
}

#[cfg(all(test, feature = "native-tests"))]
#[path = "../tests/live_test.rs"]
#[allow(unsafe_code)]
mod live;
