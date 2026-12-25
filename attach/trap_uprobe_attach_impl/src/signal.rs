// SPDX-License-Identifier: MIT
use super::*;
use bpftime_attach_common::tls;
use bpftime_runtime::{bpftime_callback_state, enter_callback, Override};
use core::{cell::Cell, mem::transmute, ptr::NonNull};

// Linux LP64 signal constants and ABI prefixes used by the trap backend.
pub(crate) const SIGTRAP: i32 = 5;
const SIG_DFL: usize = 0;
const SIG_IGN: usize = 1;
pub(crate) const SA_SIGINFO: i32 = 4;
const SA_RESTART: i32 = 0x10000000;
const SA_NODEFER: i32 = 0x40000000;

#[derive(Default)]
#[repr(C)]
pub(crate) struct SigAction {
    pub sa_sigaction: usize,
    _mask: [u64; 16],
    pub sa_flags: i32,
    _restorer: usize,
}

// Only the prefixes through si_code and the general registers are accessed.
// x86 stores the signal mask after mcontext. On arm64 and riscv64 the mask
// precedes mcontext, which is aligned to 16 bytes for the vector registers.
#[repr(C)]
pub(crate) struct SigInfo {
    _head: [i32; 2],
    pub si_code: i32,
}

#[repr(C)]
struct UContext {
    _head: [usize; 5],
    #[cfg(not(target_arch = "x86_64"))]
    _mask_and_padding: [u64; 17],
    #[cfg(target_arch = "aarch64")]
    _fault_address: u64,
    pub regs: arch::Gprs,
}

static PREVIOUS: AtomicPtr<SigAction> = AtomicPtr::new(null_mut());

#[derive(Clone, Copy)]
struct Frame {
    // Code records outlive detach. A null site denotes an unused, zeroed frame.
    site: Option<&'static Code>,
    ret: u64,
    sp: u64,
}

// Shared only with nested traps on the owning thread. Helpers may run while a
// callback is live, so updates never borrow the whole state mutably.
struct Slot {
    owned: AtomicBool,
    stack: [Cell<Frame>; 128],
    pending: Cell<usize>,
    regs: Cell<Option<NonNull<(arch::Regs, bool)>>>,
}

impl Slot {
    fn watch(&self, code: &'static Code, sp: u64, ra: &mut u64) {
        if let Some(slot) = self.stack.get(self.pending.get()) {
            let (site, ret) = (Some(code), *ra);
            slot.set(Frame { site, ret, sp });
            self.pending.set(self.pending.get() + 1);
            *ra = trampoline as Ptr as u64;
        }
    }

    fn pop(&self, sp: u64) -> Option<Frame> {
        let stack = self.stack.get(..self.pending.get())?;
        let index = stack.iter().rposition(|f| f.get().sp.wrapping_add(8) >= sp);
        self.pending.set(index.unwrap_or(0));
        Some(stack[index?].get())
    }
}

// A return probe always lands on the same breakpoint in executable text.
#[unsafe(naked)]
pub(super) extern "C" fn trampoline() {
    core::arch::naked_asm!(".long {}", const arch::BREAK);
}

// Only a host disposition needs saving. None means our handler is installed.
fn disposition() -> Result<Option<SigAction>, i32> {
    let mut old = SigAction::default();
    return_if!(
        unsafe { sigaction(SIGTRAP, null(), (&raw mut old).cast()) } != 0,
        Err(-EIO)
    );
    Ok((old.sa_sigaction != on_trap as Ptr as usize).then_some(old))
}

pub(super) fn install() -> Result<(), i32> {
    let old = some_or_return!(disposition()?, Ok(()));
    let action = SigAction {
        sa_sigaction: on_trap as Ptr as usize,
        sa_flags: SA_SIGINFO | SA_NODEFER | SA_RESTART,
        ..SigAction::default()
    };
    unsafe {
        bpftime_runtime::signal_fork_reset(reset_slots)?;
        PREVIOUS.store(from_ref(retain(old)?).cast_mut(), Release);
        return_if!(
            sigaction(SIGTRAP, (&raw const action).cast(), null_mut()) != 0,
            Err(-EIO)
        );
    }
    Ok(())
}

#[cfg(not(test))]
#[used]
#[link_section = ".fini_array"]
static UNINSTALL: extern "C" fn() = uninstall;
#[cfg(not(test))]
extern "C" fn uninstall() {
    let prev = PREVIOUS.load(Acquire);
    if !prev.is_null() && matches!(disposition(), Ok(None)) {
        unsafe { sigaction(SIGTRAP, prev.cast(), null_mut()) };
    }
}

// Only the outermost handler can claim or release a return stack.
struct Slots([Slot; 1024]);
unsafe impl Sync for Slots {}
// Zero means unclaimed, no live register snapshot and no pending frames.
static SLOTS: Slots = unsafe { core::mem::zeroed() };

fn reset_slots() {
    let current = tls().get();
    // The owner vanished at fork. Reinitialize before allowing reuse.
    for slot in &SLOTS.0 {
        if current.is_none_or(|stack| !core::ptr::eq(stack, slot)) {
            slot.pending.set(0);
            slot.regs.set(None);
            slot.owned.store(false, Release);
        }
    }
}

core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    ".balign 8",
    "trap_slot: .zero 8",
    ".popsection"
);

// The initial-exec slot is one nullable pointer. Nested signals may access
// it too, so never borrow its contents exclusively.
type Tls = Cell<Option<&'static Slot>>;
fn tls() -> &'static Tls {
    unsafe { &*tls!("trap_slot", Tls) }
}

fn claim(tls: &Tls) -> Option<&'static Slot> {
    return_if!(tls.get().is_some(), tls.get());
    let slot = SLOTS.0.iter().find(|s| {
        s.owned
            .compare_exchange(false, true, Acquire, Relaxed)
            .is_ok()
    });
    #[cfg(test)]
    if slot.is_none() {
        EXHAUSTED.fetch_add(1, Relaxed);
    }
    tls.set(slot);
    slot
}

fn release(tls: &Tls) {
    #[cfg(test)]
    assert_eq!(unsafe { (*bpftime_callback_state()).signal_depth }, 1);
    if let Some(s) = tls.get().filter(|s| s.pending.get() == 0) {
        tls.set(None);
        s.owned.store(false, Release);
    }
}

fn value(arg: Option<u32>) -> Option<u64> {
    // Only the synchronous callback publishes a live snapshot.
    let (r, returning) = unsafe { tls().get()?.regs.get()?.as_ref() };
    match arg {
        Some(i) => arch::arg(r, i as usize),
        None => returning.then(|| arch::retval(r)),
    }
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

unsafe fn run(code: &'static Code, r: &mut arch::Gprs, s: &Slot, kind: i32) -> bool {
    // Successful trap targets are never reclaimed while a signal can arrive.
    let calls = some_or_return!(unsafe { code.calls.load(Acquire).as_ref() }, false);
    let state = some_or_return!(enter_callback(), false);
    let snapshot = (arch::snapshot(*r), kind == RETURN);
    s.regs.set(Some((&snapshot).into()));
    let mut value = None;
    let cb = Override::capture(&mut value);
    let watch = unsafe { calls.invoke(state, || snapshot.0, kind, code.addr, cb) };
    s.regs.set(None);
    if kind == ENTRY && (watch || value.is_some()) {
        let sp = r[arch::SP];
        // At an x86 function entry the return address is on the caller's stack.
        #[cfg(target_arch = "x86_64")]
        let ra = unsafe { &mut *(sp as *mut u64) };
        #[cfg(not(target_arch = "x86_64"))]
        let ra = &mut r[arch::RA];
        if watch {
            s.watch(code, sp, ra);
        }
        if let Some(value) = value {
            r[arch::PC] = *ra;
            r[arch::RESULT] = value;
            if cfg!(target_arch = "x86_64") {
                r[arch::SP] += 8;
            }
        }
    }
    unsafe { (*state).depth = 0 };
    value.is_some()
}

unsafe extern "C" fn on_trap(sig: i32, info: *mut SigInfo, ctx: Ptr) {
    let state = bpftime_callback_state();
    unsafe {
        return_if!(state.is_null(), handle(sig, info, ctx, false));
        let old = (*state).signal_depth;
        (*state).signal_depth = old.wrapping_add(1);
        handle(sig, info, ctx, old == 0);
        // Release while this handler is still counted, so a nested signal
        // cannot see the slot unset while return frames are pending.
        if old == 0 {
            release(tls());
            core::sync::atomic::compiler_fence(SeqCst);
        }
        (*state).signal_depth = old;
    }
}

unsafe fn handle(sig: i32, info: *mut SigInfo, ctx: Ptr, outer: bool) {
    unsafe {
        let r = &mut (*ctx.cast::<UContext>()).regs;
        // INT3 reports the following byte. Other architectures report the trap.
        let pc = (r[arch::PC] as usize).wrapping_sub(usize::from(cfg!(target_arch = "x86_64")));
        if info.as_ref().is_none_or(|i| i.si_code > 0) {
            if pc == trampoline as Ptr as usize {
                let slot = some_or_return!(tls().get());
                let frame = some_or_return!(slot.pop(r[arch::SP]));
                r[arch::PC] = frame.ret;

                // Resume the saved site directly. A detached site has no calls,
                // even if the same address now holds different instructions.
                if let Some(code) = frame.site.filter(|_| outer) {
                    run(code, r, slot, RETURN);
                }
                return;
            }
            if let Some(code) = code_for(pc) {
                if code.addr != pc {
                    r[arch::PC] = (code.addr + code.insn.len) as u64;
                    return;
                }

                // The callback sees the entry PC. An override installs the caller's PC.
                r[arch::PC] = pc as u64;
                return_if!(outer && claim(tls()).is_some_and(|s| run(code, r, s, ENTRY)));
                if let Some(slot) = &code.slot {
                    r[arch::PC] = slot.as_ptr() as u64;
                } else {
                    #[cfg(target_arch = "riscv64")]
                    arch::emulate(r, code.insn, pc);
                }
                return;
            }
        }

        // Forward the original signal frame for host and non-breakpoint traps.
        let old = some_or_return!(PREVIOUS.load(Acquire).as_ref());
        match old.sa_sigaction {
            SIG_IGN => (),
            SIG_DFL => {
                sigaction(sig, (&raw const *old).cast(), null_mut());
                raise(sig);
            }
            p if old.sa_flags & SA_SIGINFO != 0 => {
                transmute::<usize, extern "C" fn(i32, *mut SigInfo, Ptr)>(p)(sig, info, ctx)
            }
            p => transmute::<usize, extern "C" fn(i32)>(p)(sig),
        }
    }
}

#[test]
fn fork_reclaims_sibling_slots() {
    let _registry = REGISTRY.lock().unwrap();
    let id = probes::arm(probes::add_one as Ptr as usize, ENTRY, probes::count);
    // Hold the whole pool on the parent thread without spawning 1024 threads.
    let held = [const { Tls::new(None) }; SLOTS.0.len()];
    assert!(held.iter().all(|tls| claim(tls).is_some()));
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
        unsafe {
            bpftime_callback_state().as_mut().unwrap().signal_depth = 1;
            release(tls);
            bpftime_callback_state().as_mut().unwrap().signal_depth = 0;
        }
    }
    probes::detach(id);
}
