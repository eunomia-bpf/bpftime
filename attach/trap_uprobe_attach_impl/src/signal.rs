// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use bpftime_attach_base::enter;
use bpftime_attach_common::tls;
use bpftime_runtime::{bpftime_callback_state, return_if, Callbacks, Override};
use core::cell::Cell;
use core::ptr::NonNull;
use os::*;
use state::Slot;

static PREVIOUS: AtomicPtr<SigAction> = AtomicPtr::new(null_mut());
pub(super) static TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);

fn disposition() -> Result<SigAction, i32> {
    let mut old = SigAction::default();
    let rc = unsafe { sigaction(SIGTRAP, null(), &mut old) };
    (rc == 0).then_some(old).ok_or(-EIO)
}

pub(super) fn install() -> Result<(), i32> {
    if TRAMPOLINE.load(Relaxed) == 0 {
        unsafe { bpftime_runtime::signal_fork_reset(reset_slots) }?;
        TRAMPOLINE.store(patch::slot(patch::page_size()?, None)?.leak(), Release);
    }
    let old = disposition()?;
    let mut action = SigAction::default();
    action.sa_sigaction = on_trap as *const () as usize;
    return_if!(old.sa_sigaction == action.sa_sigaction, Ok(()));
    action.sa_flags = SA_SIGINFO | SA_NODEFER | SA_RESTART;
    PREVIOUS.store(from_ref(retain(old)?).cast_mut(), Release);
    let rc = unsafe { sigaction(SIGTRAP, &action, null_mut()) };
    (rc == 0).then_some(()).ok_or(-EIO)
}

#[cfg(not(test))]
#[used]
#[link_section = ".fini_array"]
static UNINSTALL: extern "C" fn() = uninstall;

#[cfg(not(test))]
extern "C" fn uninstall() {
    let prev = PREVIOUS.load(Acquire);
    let handler = on_trap as *const () as usize;
    if !prev.is_null() && disposition().is_ok_and(|a| a.sa_sigaction == handler) {
        unsafe { sigaction(SIGTRAP, prev, null_mut()) };
    }
}

// Only the outermost handler can claim or release a return stack.
struct Slots([Slot; 1024]);
unsafe impl Sync for Slots {}
// Zero means unclaimed, no live register snapshot and no pending frames.
static SLOTS: Slots = unsafe { core::mem::zeroed() };

core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    ".balign 8",
    "trap_slot: .zero 8",
    ".popsection"
);
// The initial-exec slot is one nullable pointer. Nested signals may
// access it too, so never borrow its contents exclusively.
type Tls = Cell<Option<&'static Slot>>;

fn claim(tls: &Tls) -> Option<&'static Slot> {
    let current = tls.get();
    return_if!(current.is_some(), current);
    for slot in &SLOTS.0 {
        let claimed = slot.owned.compare_exchange(false, true, Acquire, Relaxed);
        if claimed.is_ok() {
            tls.set(Some(slot));
            return Some(slot);
        }
    }
    #[cfg(test)]
    EXHAUSTED.fetch_add(1, Relaxed);
    None
}
fn release(tls: &Tls) {
    if let Some(slot) = tls.get().filter(|s| s.idle()) {
        tls.set(None);
        slot.owned.store(false, Release);
    }
}

pub(super) fn current() -> Option<&'static Slot> {
    unsafe { (*tls!("trap_slot", Tls)).get() }
}

fn reset_slots() {
    let current = current();
    // The owner vanished at fork. Reinitialize before allowing reuse.
    for slot in &SLOTS.0 {
        if current.is_none_or(|stack| !core::ptr::eq(stack, slot)) {
            slot.reset();
        }
    }
}

fn read_regs(read: impl FnOnce(&arch::Regs, bool) -> Option<u64>) -> Option<u64> {
    let s = current()?;
    // Only lend the live stack snapshot to this helper call.
    read(unsafe { s.regs.get()?.as_ref() }, s.returning.get())
}

fn return_value() -> Option<u64> {
    read_regs(|regs, returning| returning.then(|| arch::retval(regs)))
}

pub(super) unsafe extern "C" fn helpers(_: Ptr, reg: Register, state: Ptr) -> i32 {
    unsafe { register_helpers(reg, state, [get_arg, get_ret, retval]) }
}
#[cfg_attr(trap_fixture, export_name = "bpftime_trap_get_func_arg")]
pub(crate) unsafe extern "C" fn get_arg(_: u64, n: u64, out: u64, _: u64, _: u64) -> u64 {
    let value = read_regs(|regs, _| arch::arg(regs, n as u32 as usize));
    let v = some_or_return!(value, -EINVAL as u64);
    unsafe { (out as *mut u64).write(v) };
    0
}
#[cfg_attr(trap_fixture, export_name = "bpftime_trap_get_func_ret")]
unsafe extern "C" fn get_ret(_: u64, out: u64, _: u64, _: u64, _: u64) -> u64 {
    let v = some_or_return!(return_value(), -EOPNOTSUPP as u64);
    unsafe { (out as *mut u64).write(v) };
    0
}
extern "C" fn retval(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    return_value().unwrap_or(-EOPNOTSUPP as u64)
}

unsafe fn run(code: &Code, r: &mut arch::Gprs, s: &Slot, ret: Option<usize>) -> bool {
    // Successful trap targets are never reclaimed while a signal can arrive.
    let calls = some_or_return!(unsafe { code.calls.load(Acquire).as_ref() }, false);
    let state = some_or_return!(unsafe { enter() }, false);
    let returning = ret.is_some();
    let addr = code.addr;
    let regs = arch::snapshot(r, ret.unwrap_or(addr));
    s.regs.set(Some(NonNull::from(&regs)));
    s.returning.set(returning);
    let mut value = None;
    let kind = if returning { RETURN } else { ENTRY };
    let cb = Override::capture(&mut value);
    let watch_return = unsafe { calls.invoke(state, || regs, kind, addr, cb) };
    if !returning && (watch_return || value.is_some()) {
        let sp = arch::sp(r);
        // At an x86 function entry the return address is on the caller's stack.
        #[cfg(target_arch = "x86_64")]
        let ra = unsafe { &mut *(sp as *mut u64) };
        #[cfg(not(target_arch = "x86_64"))]
        let ra = arch::ra(r);
        if watch_return {
            s.watch(addr, sp, ra);
        }
        if let Some(value) = value {
            let ret = *ra;
            arch::finish(r, value, ret);
        }
    }
    s.regs.set(None);
    unsafe { (*state).depth = 0 };
    value.is_some()
}

struct Trap<'a>(&'a Tls, *mut Callbacks);
impl Drop for Trap<'_> {
    fn drop(&mut self) {
        let p = self.1;
        if !p.is_null() {
            let depth = unsafe { (*p).signal_depth };
            if depth == 1 {
                release(self.0);
            }
            unsafe { (*p).signal_depth = depth.wrapping_sub(1) };
        }
    }
}

unsafe extern "C" fn on_trap(sig: i32, info: *mut SigInfo, ctx: Ptr) {
    let state = bpftime_callback_state();
    let outer = !state.is_null()
        && unsafe {
            (*state).signal_depth = (*state).signal_depth.wrapping_add(1);
            (*state).signal_depth == 1
        };
    let tls = unsafe { &*tls!("trap_slot", Tls) };
    let _trap = Trap(tls, state);
    let r = unsafe { &mut (*ctx.cast::<UContext>()).regs };
    let pc = arch::pc(r);
    if unsafe { info.as_ref() }.is_none_or(|i| i.si_code > 0) {
        if pc == TRAMPOLINE.load(Acquire) {
            let Some(slot) = tls.get() else { return };
            let Some(frame) = slot.pop(arch::sp(r)) else {
                return;
            };
            let ret = frame.ret as usize;
            arch::set_pc(r, ret);
            if let Some(site) = code_for(frame.function).filter(|_| outer) {
                unsafe { run(site, r, slot, Some(ret)) };
            }
            return;
        }
        if let Some(code) = code_for(pc) {
            if code.addr != pc {
                arch::set_pc(r, code.addr + code.insn.len)
            } else if !outer || !claim(tls).is_some_and(|s| unsafe { run(code, r, s, None) }) {
                if let Some(slot) = &code.slot {
                    arch::set_pc(r, slot.as_ptr() as usize);
                } else {
                    #[cfg(target_arch = "riscv64")]
                    arch::emulate(r, code.insn, code.addr)
                }
            }
            return;
        }
    }

    // Forward the original signal frame for host and non-breakpoint traps.
    let previous = unsafe { PREVIOUS.load(Acquire).as_ref() };
    let Some(old) = previous else { return };
    match old.sa_sigaction {
        SIG_IGN => (),
        SIG_DFL => unsafe {
            sigaction(sig, old, null_mut());
            raise(sig);
        },
        p if old.sa_flags & SA_SIGINFO != 0 => {
            let f: extern "C" fn(i32, *mut SigInfo, Ptr) = unsafe { core::mem::transmute(p) };
            f(sig, info, ctx)
        }
        p => {
            let f: extern "C" fn(i32) = unsafe { core::mem::transmute(p) };
            f(sig)
        }
    }
}

#[test]
fn fork_reclaims_sibling_slots() {
    use super::tests::{_exit, fork, wait_for_child};
    let _registry = REGISTRY.lock().unwrap();
    let addr = address(probes::add_one);
    let id = probes::arm(addr, ENTRY, probes::count);
    // Hold the whole pool on the parent thread without spawning 1024 threads.
    let held = [const { Tls::new(None) }; SLOTS.0.len()];
    for tls in &held {
        assert!(claim(tls).is_some());
    }
    std::thread::spawn(|| unsafe {
        let pid = fork();
        if pid == 0 {
            let hits = probes::HITS.load(Relaxed);
            let exhausted = EXHAUSTED.load(Relaxed);
            let value = probes::add_one(41);
            let exhaustion_delta = EXHAUSTED.load(Relaxed) - exhausted;
            let ok = value == 42
                && probes::HITS.load(Relaxed) == hits + 1
                && exhaustion_delta == 0
                && SLOTS.0.iter().all(|slot| !slot.owned.load(Relaxed));
            _exit(i32::from(!ok));
        }
        wait_for_child(pid);
    })
    .join()
    .unwrap();
    for tls in &held {
        assert!(tls.get().unwrap().owned.load(Relaxed));
        release(tls);
    }
    probes::detach(id);
}
