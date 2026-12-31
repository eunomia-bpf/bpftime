// SPDX-License-Identifier: MIT
#![cfg_attr(not(test), deny(clippy::expect_used))]
#![deny(unsafe_code)]
#![no_std]
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
//! Linux userspace probes. Zero `pub unsafe` exports; only upstream verihook calls need `unsafe`.
use bpftime_attach_common::{Addr, UprobeRead};
use bpftime_runtime::{UPROBE_TYPES as TYPES, *};
use verihook::{self as vh, engine::patch, strip_pac, Context, Hook, HookConfig};

pub fn register(ctx: Addr) -> i32 {
    register_attach(ctx, &TYPES, &InlineHook)
}

// Only the context writer updates patches. A disabled patch and its
// dispatcher remain addressable until the caller proves page quiescence.
#[derive(Default)]
struct Patch(Option<Hook<Patch, Dispatch>>, i32);
impl vh::Handler<Dispatch> for Patch {
    fn on_entry(c: &mut Context, site: &'static Dispatch) {
        dispatch(c, site, TYPES[0]);
    }
    fn on_leave(c: &mut Context, site: &'static Dispatch) {
        dispatch(c, site, TYPES[1]);
    }
}
static PATCHES: Points<Patch> = Points::new();

// Gate multi-threaded non-atomic prologues so default IH_LIVE never enters RT-signal quiesce.
fn can_live(pc: usize) -> bool {
    let one = sys::os::single_threaded();
    let mut w = [0u64; 4];
    return_if!(one || !probe_read_words(pc as u64, &mut w), one);
    #[cfg(target_arch = "x86_64")]
    let b = w.map(u64::to_ne_bytes);
    #[cfg(target_arch = "x86_64")]
    return patch::intel(b.as_flattened(), &[], pc, true, pc, &mut [0; 64]).is_ok();
    #[cfg(target_arch = "aarch64")]
    let ins = [w[0] as u32, (w[0] >> 32) as u32, w[1] as u32];
    #[cfg(target_arch = "aarch64")]
    return pc & 3 == 0 && patch::arm64(ins, pc, true, pc, &mut [0; 16]).is_ok();
}

#[allow(unsafe_code)]
fn arm(p: &mut Patch, calls: &Dispatch, first: bool, pc: usize, leave: bool) -> (i32, bool) {
    return_if!(p.1 < 0, (p.1, true));
    if let Some(h) = &p.0 {
        return_if!(!first && !leave, (0, true));
        // SAFETY: uprobe targets preserve normal return frames while a return probe is active.
        let r = unsafe { h.set_leave(leave) };
        let r = if first && r.is_ok() { h.enable() } else { r };
        return (r.err().unwrap_or(0), true);
    }
    let mut cfg = HookConfig::default();
    (cfg.entry, cfg.leave, cfg.flags) = (true, leave, vh::IH_LIVE);
    // SAFETY: `PATCHES` keeps `calls` pinned in a private mapping until process exit.
    let open = |c| unsafe { Hook::attach(pc, &*core::ptr::from_ref(calls), c) };
    let mut res = if can_live(pc) {
        open(cfg)
    } else {
        Err((None, -95))
    };
    if matches!(res, Err((None, -95))) && env(c"BPFTIME_INLINE_HOOK_QUIESCENT", |v| v == Some(b"1"))
    {
        cfg.flags = vh::IH_QUIESCENT;
        res = open(cfg);
    }
    // Failed RX restoration leaves a disabled native site for quiescent recovery.
    (p.0, p.1) = res.map_or_else(|(h, rc)| (h, rc), |h| (Some(h), 0));
    (p.1, p.0.is_some())
}

struct InlineHook;

impl UprobeRead for InlineHook {
    fn read_uprobe(arg: Option<u32>) -> Option<u64> {
        let idx = arg.map(|i| i as usize);
        with_callback_context(|c: &Context| idx.map_or(Some(c.retval), |i| c.args.get(i).copied()))?
    }
}

impl Attach for InlineHook {
    fn attach(&self, g: &mut AttachGuard, cb: Callback, pc: usize, kind: i32) -> Result<i32, i32> {
        return_if!(pc == 0 || !TYPES.contains(&kind), Err(-22));
        PATCHES.attach(g, (pc, 0), kind, cb, |p, calls, prev| {
            arm(p, calls, prev.is_none(), pc, kind == TYPES[1])
        })
    }
    #[allow(unsafe_code)]
    fn detach(&self, g: &mut AttachGuard, id: i32) -> i32 {
        PATCHES.detach(g, id, |p, kind, last| {
            let h = some_or_return!(&p.0, 0);
            return_if!(last, h.detach().err().unwrap_or(0));
            // SAFETY: disabling leave removes the return trampoline without relying on return frames.
            return_if!(
                kind == TYPES[1],
                unsafe { h.set_leave(false) }.err().unwrap_or(0)
            );
            0
        })
    }
    fn flags(&self) -> u8 {
        ATTACH_UPROBE | ATTACH_UPROBE_SYM
    }
    fn helpers(&self) -> HelperList {
        Self::HELPERS
    }
    fn stack(&self, frames: &mut [u64]) -> Option<i32> {
        Some(with_callback_context(|c| walk_stack(c, frames, probe_read_words)).unwrap_or(0))
    }
}

#[allow(unsafe_code)]
pub fn reclaim_quiescent() -> i32 {
    let one = |p: &mut Patch| {
        let Some(h) = p.0.take() else { return 0 };
        // SAFETY: `reclaim_states` only calls this when the site has no links or active readers.
        let res = unsafe { h.reclaim_quiescent() };
        match res {
            Ok(()) => {
                p.1 = 0;
                0
            }
            Err((h, rc)) => {
                p.0 = Some(h);
                rc
            }
        }
    };
    with_attach_writer(|g| PATCHES.reclaim_states(g, one)).unwrap_or(-16)
}

// bpftime_pt_regs.h. Synthesize Linux user selectors and EL0t mode.
#[cfg(target_arch = "x86_64")]
fn registers(c: &Context, _: bool, pc: Option<u64>) -> [u64; 21] {
    let (g, a) = (&c.gpr, &c.args);
    let (ip, sp) = pc.map_or((c.ip, c.sp), |p| (p, c.sp.wrapping_add(8)));
    [
        g[15], g[14], g[13], g[12], g[6], g[1], g[11], g[10], a[5], a[4], c.retval, a[3], a[2],
        a[1], a[0], 0, ip, 0x33, c.flags, sp, 0x2b,
    ]
}
#[cfg(target_arch = "aarch64")]
fn registers(c: &Context, leave: bool, pc: Option<u64>) -> [u64; 34] {
    let mut r = [0; 34];
    r[0] = if leave { c.retval } else { c.args[0] };
    r[1..8].copy_from_slice(&c.args[1..]);
    r[8..31].copy_from_slice(&c.gpr[8..31]);
    r[31..].copy_from_slice(&[c.sp, pc.unwrap_or(c.ip), c.flags & !0xf]);
    r
}

fn dispatch(c: &mut Context, site: &Dispatch, kind: i32) {
    let (leave, mut cur) = (kind == TYPES[1], usize::MAX);
    let pc = leave.then(|| vh::resolve_return_pc(vh::saved_return_pc(), c.sp as _, &mut cur));
    let pc = pc.map(|raw| strip_pac(raw as u64)).filter(|&pc| pc != 0);
    let reg = |c: &Context| registers(c, leave, pc);
    let v = some_or_return!(site.invoke_scoped(c, reg, kind, c.ip as _, true).1);
    c.set_override(v);
}

// At entry and after the callee's epilogue, rbp/x29 is the caller's FP.
fn walk_stack(c: &Context, frames: &mut [u64], read: impl Fn(u64, &mut [u64]) -> bool) -> i32 {
    let [ip, rest @ ..] = frames else { return 0 };
    return_if!(c.ip == 0, 0);
    *ip = c.ip;
    return_if!(rest.is_empty() || c.sp == 0, 1);
    // On leave the callee has already consumed its return address.
    let (saved, sp) = (vh::saved_return_pc() as u64, c.sp);
    #[cfg(target_arch = "x86_64")]
    let mut rec = [c.gpr[6], saved];
    #[cfg(target_arch = "x86_64")]
    return_if!(saved == 0 && (sp & 7 != 0 || !read(sp, &mut rec[1..])), 1);
    #[cfg(target_arch = "aarch64")]
    let mut rec = [c.gpr[29], if saved == 0 { c.gpr[30] } else { saved }];
    // A tail call can leave another pending return stub even in the saved PC.
    let (mut cur, mut min_sp, mut n, cap) = (usize::MAX, sp, 1, rest.len() + 1);
    let step = |lo: &mut u64, fp, out: &mut [u64; 2]| {
        let ok = fp >= *lo && fp & 15 == 0 && read(fp, out);
        *lo = fp.saturating_add(1);
        ok
    };
    for frame in rest {
        let [fp, raw] = rec;
        let pc = strip_pac(vh::resolve_return_pc(raw as usize, min_sp as usize, &mut cur) as u64);
        return_if!(pc == 0, n as i32);
        (*frame, n) = (pc, n + 1);
        return_if!(n == cap || !step(&mut min_sp, fp, &mut rec), n as i32);
        // Under IH_STACK_FRAME, skip the trampoline's synthetic [saved_fp, return_pc] frame.
        let synth = pc != strip_pac(raw) && strip_pac(rec[1]) == pc;
        return_if!(synth && !step(&mut min_sp, rec[0], &mut rec), n as i32);
    }
    n as i32
}

#[cfg(all(test, feature = "native-tests"))]
#[allow(unsafe_code)]
#[path = "../tests/live_test.rs"]
mod live;
