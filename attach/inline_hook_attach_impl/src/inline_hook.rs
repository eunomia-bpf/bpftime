// SPDX-License-Identifier: MIT
#![deny(unsafe_code)]
//! Linux userspace probes. Zero `pub unsafe` exports; only two upstream verihook calls need `unsafe`.
use bpftime_attach_common::Addr;
use bpftime_runtime::{
    probe_read_words, register_attach, return_if, some_or_return, with_attach_writer,
    with_callback_context, Attach, AttachGuard, Callback, Dispatch, Points, ATTACH_UPROBE, ATTACH_UPROBE_SYM,
    UPROBE_TYPES as TYPES,
};
use verihook::{AttachResult, Context, Handler, Hook, HookConfig, IH_LIVE, IH_QUIESCENT};
const ENTRY: i32 = 6;
const LEAVE: i32 = 7;

pub fn register(ctx: Addr) -> i32 {
    register_attach(ctx, &TYPES, &BACKEND)
}

// Only the context writer updates patches. A disabled patch and its
// dispatcher remain addressable until the caller proves page quiescence.
#[derive(Default)]
struct Patch(Option<Hook<Patch, Dispatch>>, i32);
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
    return_if!(p.1 < 0, (p.1, true));
    if let Some(h) = &p.0 {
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
    (p.0, p.1) = res.map_or_else(|(h, rc)| (h, rc), |h| (Some(h), 0));
    (p.1, p.0.is_some())
}

struct InlineHook;
static BACKEND: InlineHook = InlineHook;

impl Attach for InlineHook {
    #[allow(unsafe_code)]
    fn attach(&self, g: &mut AttachGuard, cb: Callback, pc: usize, kind: i32) -> Result<i32, i32> {
        return_if!(pc == 0 || !TYPES.contains(&kind), Err(-22));
        PATCHES.attach(g, (pc, 0), kind, cb, |p, calls, prev| {
            arm(p, prev.is_none(), kind == LEAVE, |cfg| unsafe {
                // SAFETY: `PATCHES` keeps `calls` pinned in a private mapping until process exit.
                Hook::attach(pc, &*core::ptr::from_ref(calls), cfg)
            })
        })
    }
    fn detach(&self, g: &mut AttachGuard, id: i32) -> i32 {
        PATCHES.detach(g, id, |p, kind, last| {
            let h = some_or_return!(&p.0, 0);
            return_if!(last, h.detach().err().unwrap_or(0));
            return_if!(kind == LEAVE, h.set_leave(false).err().unwrap_or(0));
            0
        })
    }
    fn flags(&self) -> u8 {
        ATTACH_UPROBE | ATTACH_UPROBE_SYM
    }
    fn uprobe(&self, arg: Option<u32>) -> Option<u64> {
        with_callback_context::<Context, _>(|c| match arg {
            Some(n) => c.args.get(n as usize).copied(),
            None => Some(c.retval),
        })
        .flatten()
    }
    fn stack(&self, frames: &mut [u64]) -> Option<i32> {
        let f = |c: &Context| if c.ip == 0 { 0 } else { walk_stack(c, frames, probe_read_words) };
        Some(with_callback_context(f).unwrap_or(0))
    }
}

#[allow(unsafe_code)]
pub fn reclaim_quiescent() -> i32 {
    with_attach_writer(|g| {
        PATCHES.reclaim_states(g, |p| {
            // SAFETY: `reclaim_states` only calls this when the site has no links or active readers.
            if let Err((h, rc)) = unsafe { some_or_return!(p.0.take(), 0).reclaim_quiescent() } {
                p.0 = Some(h);
                return rc;
            }
            p.1 = 0;
            0
        })
    })
    .unwrap_or(-16)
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
    let (_, res) = site.invoke_scoped(c, |c| registers(c, KIND == LEAVE), KIND, c.ip as _, true);
    if let Some(value) = res {
        c.set_override(value);
    }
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
        let ok = n < cap && fp >= c.sp && fp & 15 == 0;
        return_if!(!ok || !read(fp, &mut record), n as i32);
        (min_sp, pc) = ((fp as usize).saturating_add(1), record[1]);
        fp = if record[0] > fp { record[0] } else { 0 };
    }
    n as i32
}

#[cfg(all(test, feature = "native-tests"))]
#[allow(unsafe_code)]
#[path = "../tests/live_test.rs"]
mod live;
