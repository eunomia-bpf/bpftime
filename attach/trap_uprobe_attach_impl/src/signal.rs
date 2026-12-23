// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use bpftime_attach_base::enter;
use bpftime_attach_common::tls;
use bpftime_runtime::{bpftime_callback_state, return_if, Override};
use core::cell::Cell;
use os::{sigaction, SigAction, SigInfo, UContext, SA_NODEFER, SA_RESTART, SA_SIGINFO, SIGTRAP};
use state::{Frame, Slot};

static PREVIOUS: AtomicPtr<SigAction> = AtomicPtr::new(null_mut());
static TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);

fn disposition() -> Result<SigAction, i32> {
    let mut old = SigAction::default();
    let rc = unsafe { sigaction(SIGTRAP, null(), &mut old) };
    (rc == 0).then_some(old).ok_or(-os::EIO)
}

pub(super) fn install(writer: &mut Writer) -> Result<(), i32> {
    if TRAMPOLINE.load(Relaxed) == 0 {
        TRAMPOLINE.store(patch::slot(patch::page_size()?, None)?.leak(), Release);
    }
    let old = disposition()?;
    let handler = on_trap as *const () as usize;
    return_if!(old.sa_sigaction == handler, Ok(()));
    let mut action = SigAction::default();
    action.sa_sigaction = handler;
    action.sa_flags = SA_SIGINFO | SA_NODEFER | SA_RESTART;
    PREVIOUS.store(from_ref(writer.retain(old)?).cast_mut(), Release);
    let rc = unsafe { sigaction(SIGTRAP, &action, null_mut()) };
    (rc == 0).then_some(()).ok_or(-os::EIO)
}

#[cfg(not(test))]
#[used]
#[link_section = ".fini_array"]
static UNINSTALL: extern "C" fn() = uninstall;

#[cfg(not(test))]
extern "C" fn uninstall() {
    let prev = PREVIOUS.load(Acquire);
    if !prev.is_null()
        && disposition().is_ok_and(|a| a.sa_sigaction == on_trap as *const () as usize)
    {
        unsafe { sigaction(SIGTRAP, prev, null_mut()) };
    }
}

unsafe fn forward(sig: i32, info: *mut SigInfo, ctx: Ptr) {
    let Some(old) = (unsafe { PREVIOUS.load(Acquire).as_ref() }) else {
        return;
    };
    match old.sa_sigaction {
        os::SIG_IGN => (),
        os::SIG_DFL => {
            unsafe { sigaction(sig, old, null_mut()) };
            unsafe { os::raise(sig) };
        }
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

// Only the owning thread accesses the cells. Nested callbacks see a
// non-null regs pointer and skip dispatch.
struct Slots([Slot; 1024]);
unsafe impl Sync for Slots {}
static SLOTS: Slots = Slots([const { Slot::new() }; 1024]);

core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    ".balign 8",
    "trap_slot: .zero 8",
    ".popsection"
);
// Keep raw field accesses across the callback, which may reenter TLS.
unsafe fn invoke(e: &Entry, regs: *mut arch::Regs, ip: usize) {
    let Some(state) = (unsafe { enter() }) else {
        return;
    };
    let overriding = e.kind >= OVERRIDE;
    let addr = unsafe { &raw mut (*state).ip };
    let saved = unsafe { addr.replace(ip) };
    let slot = unsafe { &raw mut (*state).override_cb };
    let old = unsafe {
        slot.replace(Override {
            set: overriding.then_some(replace),
            data: null_mut(),
        })
    };
    let (run, data, size) = e.callback;
    let mut result = 0;
    let rc = unsafe { run(data, regs.cast(), size, &mut result) };
    if e.kind == REPLACE && rc >= 0 {
        replace(null_mut(), 0, result);
    }
    unsafe { slot.write(old) };
    unsafe { *addr = saved };
    unsafe { (*state).depth = 0 };
    #[cfg(test)]
    if rc < 0 {
        FAILURES.fetch_add(1, Relaxed);
    }
}

// The initial-exec slot is one nullable pointer. Nested signals may
// access it too, so never borrow its contents exclusively.
type Tls = Cell<Option<&'static Slot>>;

fn claim(tls: &Tls) -> Option<&'static Slot> {
    tls.get().or_else(|| {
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
    })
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

pub(super) fn reset_slots() -> Option<&'static Slot> {
    let current = current();
    for slot in &SLOTS.0 {
        if current.is_some_and(|stack| core::ptr::eq(stack, slot)) {
            continue;
        }
        // The owner vanished at fork. Reinitialize before allowing reuse.
        slot.reset();
    }
    current
}

extern "C" fn replace(_: Ptr, _: u64, value: u64) {
    if let Some(slot) = current().filter(|s| !s.regs.get().is_null()) {
        slot.replacement.set(Some(value))
    }
}

fn return_value() -> Option<u64> {
    let s = current()?;
    // run publishes a stack snapshot only for the duration of dispatch.
    let regs = unsafe { s.regs.get().as_ref() }?;
    s.returning.get().then(|| arch::retval(regs))
}

pub(super) unsafe extern "C" fn helpers(_: Ptr, reg: Register, state: Ptr) -> i32 {
    unsafe { register_helpers(reg, state, [get_arg, get_ret, retval]) }
}
#[cfg_attr(trap_fixture, export_name = "bpftime_trap_get_func_arg")]
pub(crate) unsafe extern "C" fn get_arg(_: u64, n: u64, out: u64, _: u64, _: u64) -> u64 {
    let value =
        current().and_then(|s| arch::arg(unsafe { s.regs.get().as_ref() }?, n as u32 as usize));
    value.map_or(-os::EINVAL as u64, |v| {
        unsafe { (out as *mut u64).write(v) };
        0
    })
}
#[cfg_attr(trap_fixture, export_name = "bpftime_trap_get_func_ret")]
unsafe extern "C" fn get_ret(_: u64, out: u64, _: u64, _: u64, _: u64) -> u64 {
    return_value().map_or(-os::EOPNOTSUPP as u64, |v| {
        unsafe { (out as *mut u64).write(v) };
        0
    })
}
extern "C" fn retval(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    return_value().unwrap_or(-os::EOPNOTSUPP as u64)
}

unsafe fn run(site: &Site, r: &mut arch::Gprs, s: &Slot, ret: Option<usize>) -> Option<u64> {
    return_if!(!s.regs.get().is_null(), None);
    let returning = ret.is_some();
    let mut regs = arch::snapshot(r, ret.unwrap_or(site.code.addr));
    let regs = &raw mut regs;
    s.regs.set(regs);
    s.returning.set(returning);
    s.replacement.set(None);
    let mut watch_return = false;
    for e in entries(site) {
        if e.kind == RETURN && !returning {
            watch_return |= e.enabled.load(SeqCst);
            continue;
        }
        if (returning && e.kind != RETURN) || !s.enter(e) {
            continue;
        }
        if e.enabled.load(SeqCst) {
            unsafe { invoke(e, regs, site.code.addr) };
        }
        s.leave(e);
    }
    if watch_return
        && s.push(Frame {
            function: site.code.addr,
            ret: unsafe { *arch::ra(r) },
            sp: arch::sp(r),
        })
    {
        unsafe { *arch::ra(r) = TRAMPOLINE.load(Acquire) as u64 };
    }
    let value = s.replacement.get();
    s.regs.set(null());
    value
}

fn resume(code: &Code, r: &mut arch::Gprs) {
    if let Some(slot) = &code.slot {
        arch::set_pc(r, slot.as_ptr() as usize);
    } else {
        #[cfg(target_arch = "riscv64")]
        arch::emulate(r, code.insn, code.addr)
    }
}

unsafe extern "C" fn on_trap(sig: i32, info: *mut SigInfo, ctx: Ptr) {
    let state = bpftime_callback_state();
    if !state.is_null() {
        unsafe { (*state).signal_depth = (*state).signal_depth.wrapping_add(1) };
    }
    let tls = unsafe { &*tls!("trap_slot", Tls) };
    let r = unsafe { &mut (*ctx.cast::<UContext>()).regs };
    let pc = arch::pc(r);
    if !info.is_null() && unsafe { (*info).si_code } <= 0 {
        unsafe { forward(sig, info, ctx) };
    } else if pc == TRAMPOLINE.load(Acquire) {
        if let Some(slot) = tls.get() {
            if let Some(frame) = slot.pop(arch::sp(r)) {
                arch::set_pc(r, frame.ret as usize);
                if let Some(site) = find_site(frame.function) {
                    unsafe { run(site, r, slot, Some(frame.ret as usize)) };
                }
            }
        }
    } else if let Some(site) = sites().find(|site| {
        let c = &site.code;
        pc == c.addr
            || c.slot
                .as_ref()
                .is_some_and(|m| pc == m.as_ptr() as usize + c.insn.len)
    }) {
        let code = &site.code;
        if code.addr != pc {
            arch::set_pc(r, code.addr + code.insn.len)
        } else if let Some(value) = claim(tls).and_then(|slot| unsafe { run(site, r, slot, None) })
        {
            let ret = unsafe { *arch::ra(r) };
            arch::finish(r, value, ret);
        } else {
            resume(code, r);
        }
    } else {
        unsafe { forward(sig, info, ctx) };
    }
    release(tls);
    if !state.is_null() {
        unsafe { (*state).signal_depth = (*state).signal_depth.wrapping_sub(1) };
    }
}

#[test]
fn fork_reclaims_sibling_slots() {
    use super::tests::{_exit, fork, wait_for_child};
    let _registry = REGISTRY.lock().unwrap();
    let addr = probes::add_one as *const () as usize;
    probes::arm(addr, ENTRY, probes::count);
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
    probes::detach(addr, ENTRY);
}
