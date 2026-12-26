// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use bpftime_attach_common::tls;
use bpftime_runtime::{bpftime_callback_state, enter_callback, Override};
use os::*;
use state::{Frame, Slot, Tls};

static PREVIOUS: AtomicPtr<SigAction> = AtomicPtr::new(null_mut());
type SigHandler = extern "C" fn(i32, *mut SigInfo, Ptr);

#[unsafe(naked)]
pub(super) extern "C" fn trampoline() {
    core::arch::naked_asm!(".long {}", const arch::BREAK);
}

fn sigtrap(sig: i32, new: Option<&SigAction>, old: Option<&mut SigAction>) -> Result<(), i32> {
    let n = new.map_or(null(), |a| (&raw const *a).cast());
    let o = old.map_or(null_mut(), |a| (&raw mut *a).cast());
    (unsafe { sigaction(sig, n, o) } == 0)
        .then_some(())
        .ok_or(-EIO)
}

pub(super) fn install() -> Result<(), i32> {
    let mut old = SigAction::default();
    sigtrap(SIGTRAP, None, Some(&mut old))?;
    return_if!(old.sa_sigaction == on_trap as Ptr as usize, Ok(()));
    unsafe { bpftime_runtime::signal_fork_reset(reset_slots) }?;
    let mut act = SigAction::default();
    (act.sa_sigaction, act.sa_flags) = (on_trap as Ptr as usize, SA_SIGINFO | 0x5000_0000);
    PREVIOUS.store(from_ref(retain(old)?).cast_mut(), Release);
    sigtrap(SIGTRAP, Some(&act), None)
}

struct Slots([Slot; 1024]);
unsafe impl Sync for Slots {}
static SLOTS: Slots = Slots([const { Slot::new() }; 1024]);

fn reset_slots() {
    state::reset_slots(&SLOTS.0, tls().get());
}

core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    ".balign 8",
    "trap_slot: .zero 8",
    ".popsection"
);

fn tls() -> &'static Tls {
    unsafe { &*tls!("trap_slot", Tls) }
}

fn swap_depth(next: Option<u32>) -> Option<u32> {
    let st = unsafe { bpftime_callback_state().as_mut()? };
    let prev = st.signal_depth;
    st.signal_depth = next.unwrap_or_else(|| prev.wrapping_add(1));
    Some(prev)
}

fn value(arg: Option<u32>) -> Option<u64> {
    let (r, ret) = unsafe { tls().get()?.regs.get()?.as_ref() };
    arg.map_or_else(
        || ret.then(|| arch::retval(r)),
        |i| arch::arg(r, i as usize),
    )
}

pub(super) unsafe extern "C" fn helpers(_: Ptr, reg: Register, state: Ptr) -> i32 {
    unsafe { register_helpers(reg, state, [get_arg, get_ret, retval]) }
}

#[cfg_attr(trap_fixture, export_name = "bpftime_trap_get_func_arg")]
pub(crate) unsafe extern "C" fn get_arg(_: u64, n: u64, out: u64, _: u64, _: u64) -> u64 {
    unsafe { (out as *mut u64).write(some_or_return!(value(Some(n as u32)), -EINVAL as u64)) };
    0
}

#[cfg_attr(trap_fixture, export_name = "bpftime_trap_get_func_ret")]
unsafe extern "C" fn get_ret(_: u64, out: u64, _: u64, _: u64, _: u64) -> u64 {
    unsafe { (out as *mut u64).write(some_or_return!(value(None), -EOPNOTSUPP as u64)) };
    0
}

extern "C" fn retval(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    value(None).unwrap_or(-EOPNOTSUPP as u64)
}

fn run(code: &'static Code, r: &mut arch::Gprs, s: &Slot, kind: i32) -> bool {
    let calls = code.calls.load(Acquire);
    return_if!(calls.is_null(), false);
    let st = some_or_return!(enter_callback(), false);
    let (snap, mut val) = ((arch::snapshot(*r), kind == RETURN), None);
    s.regs.set(Some((&snap).into()));
    let cb = Override::capture(&mut val);
    let watch = unsafe {
        let w = calls
            .as_ref()
            .is_some_and(|c| c.invoke(st, || snap.0, kind, code.addr, cb));
        _ = st.as_mut().map(|s| s.depth = 0);
        w
    };
    s.regs.set(None);
    if kind == ENTRY && (watch || val.is_some()) {
        let sp = r[arch::SP];
        #[cfg(target_arch = "x86_64")]
        let ra = some_or_return!(unsafe { (sp as *mut u64).as_mut() }, false);
        #[cfg(not(target_arch = "x86_64"))]
        let ra = &mut r[arch::RA];
        if watch {
            s.watch(code, sp, ra, trampoline as Ptr as u64);
        }
        if let (ret, Some(v)) = (*ra, val) {
            (r[arch::PC], r[arch::RESULT]) = (ret, v);
            r[arch::SP] += u64::from(cfg!(target_arch = "x86_64")) * 8;
        }
    }
    val.is_some()
}

fn dispatch(r: &mut arch::Gprs, trap: bool, outer: bool) -> bool {
    return_if!(!trap, false);
    let pc = (r[arch::PC] as usize).wrapping_sub(usize::from(cfg!(target_arch = "x86_64")));
    if pc == trampoline as Ptr as usize {
        let hit = tls().get().and_then(|s| Some((s, s.pop(r[arch::SP])?)));
        if let Some((s, Frame(site, ret, _))) = hit {
            r[arch::PC] = ret;
            _ = site.filter(|_| outer).map(|c| run(c, r, s, RETURN));
        }
        return true;
    }
    let code = some_or_return!(code_for(pc), false);
    if code.addr != pc {
        r[arch::PC] = (code.addr + code.insn.len) as u64;
        return true;
    }
    r[arch::PC] = pc as u64;
    let hit = outer && state::claim(&SLOTS.0, tls()).is_some_and(|s| run(code, r, s, ENTRY));
    return_if!(hit, true);
    if let Some(slot) = &code.slot {
        r[arch::PC] = slot.as_ptr() as u64;
    } else {
        #[cfg(target_arch = "riscv64")]
        arch::emulate(r, code.insn, pc);
    }
    true
}

unsafe extern "C" fn on_trap(sig: i32, info: *mut SigInfo, ctx: Ptr) {
    let old = swap_depth(None);
    let (u, trap) = unsafe {
        let trap = info.as_ref().is_none_or(|i| i.si_code > 0);
        (ctx.cast::<UContext>().as_mut(), trap)
    };
    if u.is_some_and(|u| !dispatch(&mut u.regs, trap, old == Some(0))) {
        unsafe {
            if let Some(p) = PREVIOUS.load(Acquire).as_ref() {
                match p.sa_sigaction {
                    1 => {}
                    0 => _ = (sigtrap(sig, Some(p), None), raise(sig)),
                    f if p.sa_flags & SA_SIGINFO != 0 => {
                        core::mem::transmute::<usize, SigHandler>(f)(sig, info, ctx)
                    }
                    f => core::mem::transmute::<usize, extern "C" fn(i32)>(f)(sig),
                }
            }
        }
    }
    // Release while this handler is still counted, so a nested signal
    // cannot see the slot unset while return frames are pending.
    if let Some(d) = old {
        if d == 0 {
            #[cfg(test)]
            assert_eq!(swap_depth(Some(1)), Some(1));
            state::release(tls());
            core::sync::atomic::compiler_fence(SeqCst);
        }
        swap_depth(Some(d));
    }
}

#[test]
fn fork_reclaims_sibling_slots() {
    let _registry = REGISTRY.lock().unwrap();
    let id = probes::arm(probes::add_one as Ptr as usize, ENTRY, probes::count);
    let held = [const { Tls::new(None) }; SLOTS.0.len()];
    assert!(held.iter().all(|tls| state::claim(&SLOTS.0, tls).is_some()));
    tests::in_forked_child(|| {
        let (hits, exhausted) = (probes::HITS.load(Relaxed), EXHAUSTED.load(Relaxed));
        probes::add_one(41) == 42
            && probes::HITS.load(Relaxed) == hits + 1
            && EXHAUSTED.load(Relaxed) == exhausted
            && SLOTS.0.iter().all(|slot| !slot.owned.load(Relaxed))
    });
    for tls in &held {
        assert!(tls.get().unwrap().owned.load(Relaxed));
        assert_eq!(swap_depth(Some(1)), Some(0));
        state::release(tls);
        assert_eq!(swap_depth(Some(0)), Some(1));
    }
    probes::detach(id);
}
