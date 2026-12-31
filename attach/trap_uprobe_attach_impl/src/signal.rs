// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use bpftime_runtime::sys::abi::{SA_NODEFER, SA_RESTART, SA_SIGINFO, SIGTRAP};
use bpftime_runtime::{bpftime_callback_state, tls, with_callback_context};
use os::{raise, EIO};
use state::{Slot, Tls};

#[derive(Default)]
#[repr(C)]
pub(crate) struct SigAction {
    pub sa_sigaction: usize,
    _mask: [u64; 16],
    pub sa_flags: i32,
    _restorer: usize,
}
// Only the prefixes through si_code and the general registers are accessed.
// x86 stores the signal mask after mcontext; arm64/riscv64 place it before.
#[repr(C)]
pub(crate) struct SigInfo {
    _head: [i32; 2],
    pub si_code: i32,
}
#[repr(C)]
struct UContext {
    _head: [usize; 5],
    #[cfg(not(target_arch = "x86_64"))]
    _mask: [u64; 17],
    #[cfg(target_arch = "aarch64")]
    _fault: u64,
    regs: arch::Gprs,
}

static PREVIOUS: AtomicPtr<SigAction> = AtomicPtr::new(null_mut());
type SigHandler = unsafe extern "C" fn(i32, *mut SigInfo, Ptr);

// A return probe always lands on the same breakpoint in executable text.
#[unsafe(naked)]
pub(super) extern "C" fn trampoline() {
    core::arch::naked_asm!(".long {}", const arch::BREAK);
}

extern "C" {
    fn sigaction(sig: i32, new: Option<&SigAction>, old: Option<&mut SigAction>) -> i32;
}

pub(super) fn sigtrap(new: Option<&SigAction>, old: Option<&mut SigAction>) -> Result<(), i32> {
    let rc = unsafe { sigaction(SIGTRAP, new, old) };
    (rc == 0).then_some(()).ok_or(-EIO)
}

pub(super) fn install() -> Result<(), i32> {
    // Only a host disposition needs saving. None means our handler is installed.
    let mut old = SigAction::default();
    sigtrap(None, Some(&mut old))?;
    return_if!(old.sa_sigaction == on_trap as Ptr as usize, Ok(()));
    unsafe { bpftime_runtime::signal_fork_reset(|| state::reset_slots(tls().get())) }?;
    let (mut act, flags) = (SigAction::default(), SA_SIGINFO | SA_NODEFER | SA_RESTART);
    (act.sa_sigaction, act.sa_flags) = (on_trap as Ptr as usize, flags);
    PREVIOUS.store(from_ref(retain(old)?).cast_mut(), Release);
    sigtrap(Some(&act), None)
}

// Only the outermost handler can claim or release a return stack.
pub(super) struct Slots(pub(super) [Slot; 1024]);
unsafe impl Sync for Slots {}
// Zero means unclaimed, no live register snapshot and no pending frames.
pub(super) static SLOTS: Slots = Slots([const { Slot::new() }; 1024]);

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
    let val = next.unwrap_or_else(|| st.signal_depth.wrapping_add(1));
    Some(core::mem::replace(&mut st.signal_depth, val))
}

pub(super) fn value(arg: Option<u32>) -> Option<u64> {
    with_callback_context::<(arch::Regs, bool), _>(|(r, returning)| match arg {
        Some(i) => arch::arg(r, i as usize),
        None => returning.then(|| arch::retval(r)),
    })
    .flatten()
}

// At an x86 function entry the return address is on the caller's stack.
fn return_slot(regs: &mut arch::Gprs) -> Option<&mut u64> {
    #[cfg(target_arch = "x86_64")]
    {
        let slot = regs[arch::SP] as *mut u64;
        return_if!(!slot.is_aligned(), None);
        unsafe { slot.as_mut() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    Some(&mut regs[arch::RA])
}

fn trap(sig: i32, info: Option<&SigInfo>, ctx: Option<&mut UContext>, fwd: impl FnOnce(usize)) {
    let old = swap_depth(None);
    let outer = old == Some(0);
    let handled = info.is_none_or(|meta| meta.si_code > 0)
        && ctx.is_some_and(|uc| state::dispatch(tls(), &mut uc.regs, outer, return_slot));
    let prev = unsafe { PREVIOUS.load(Acquire).as_ref() }.filter(|_| !handled);
    if let Some(prev) = prev {
        // Forward the original signal frame for host and non-breakpoint traps (0=DFL, 1=IGN).
        match prev.sa_sigaction {
            1 => {}
            0 => _ = (sigtrap(Some(prev), None), raise(sig)),
            func if prev.sa_flags & SA_SIGINFO != 0 => fwd(func),
            func => unsafe { core::mem::transmute::<usize, unsafe extern "C" fn(i32)>(func)(sig) },
        }
    }
    // Release while this handler is still counted, so a nested signal
    // cannot see the slot unset while return frames are pending.
    if outer {
        #[cfg(test)]
        assert_eq!(swap_depth(Some(1)), Some(1));
        state::release(tls());
        core::sync::atomic::compiler_fence(SeqCst);
    }
    if let Some(depth) = old {
        let _ = swap_depth(Some(depth));
    }
}

unsafe extern "C" fn on_trap(sig: i32, info: *mut SigInfo, ctx: Ptr) {
    let (meta, uctx) = unsafe { (info.as_ref(), ctx.cast::<UContext>().as_mut()) };
    let fwd = |raw| unsafe { core::mem::transmute::<usize, SigHandler>(raw)(sig, info, ctx) };
    trap(sig, meta, uctx, fwd);
}

#[test]
fn fork_reclaims_sibling_slots() {
    let _registry = REGISTRY.lock().unwrap();
    let id = probes::arm(probes::add_one as Ptr as usize, ENTRY, probes::count);
    // Hold the whole pool on the parent thread without spawning 1024 threads.
    let held = [const { Tls::new(None) }; SLOTS.0.len()];
    assert!(held.iter().all(|tls| state::claim(tls).is_some()));
    tests::in_forked_child(|| {
        let (hits, exhausted) = (probes::HITS.load(Relaxed), EXHAUSTED.load(Relaxed));
        probes::add_one(41) == 42
            && probes::HITS.load(Relaxed) == hits + 1
            && EXHAUSTED.load(Relaxed) == exhausted
            && SLOTS.0.iter().all(|slot| !slot.owned.load(Relaxed))
    });
    for tls in &held {
        assert!(tls.get().unwrap().owned.load(Relaxed));
        // release() runs while the outermost handler still counts its depth.
        assert_eq!(swap_depth(Some(1)), Some(0));
        state::release(tls);
        assert_eq!(swap_depth(Some(0)), Some(1));
    }
    probes::detach(id);
}
