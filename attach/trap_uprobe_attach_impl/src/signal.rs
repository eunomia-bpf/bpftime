// SPDX-License-Identifier: MIT
use super::*;
use core::cell::UnsafeCell;
use os::{sigaction, SigAction, SigInfo, UContext, SA_NODEFER, SA_RESTART, SA_SIGINFO, SIGTRAP};

static PREVIOUS: AtomicPtr<SigAction> = AtomicPtr::new(null_mut());
static TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);

pub(super) unsafe fn install() -> Result<(), i32> {
    if TRAMPOLINE.load(Relaxed) == 0 {
        TRAMPOLINE.store(patch::slot(None)?, Release);
    }
    let mut old: SigAction = core::mem::zeroed();
    if sigaction(SIGTRAP, null(), &mut old) != 0 {
        return Err(-os::EIO);
    }
    let handler = on_trap as *const () as usize;
    if old.sa_sigaction == handler {
        return Ok(());
    }
    let mut action: SigAction = core::mem::zeroed();
    action.sa_sigaction = handler;
    action.sa_flags = SA_SIGINFO | SA_NODEFER | SA_RESTART;
    PREVIOUS.store(core::ptr::from_ref(retain(old)?).cast_mut(), Release);
    if sigaction(SIGTRAP, &action, null_mut()) != 0 {
        return Err(-os::EIO);
    }
    Ok(())
}

#[cfg(not(test))]
#[used]
#[link_section = ".fini_array"]
static UNINSTALL: unsafe extern "C" fn() = uninstall;

#[cfg(not(test))]
unsafe extern "C" fn uninstall() {
    let prev = PREVIOUS.load(Acquire);
    let mut current: SigAction = core::mem::zeroed();
    if !prev.is_null()
        && sigaction(SIGTRAP, null(), &mut current) == 0
        && current.sa_sigaction == on_trap as *const () as usize
    {
        sigaction(SIGTRAP, prev, null_mut());
    }
}

unsafe fn forward(sig: i32, info: *mut SigInfo, ctx: *mut c_void) {
    let Some(old) = PREVIOUS.load(Acquire).as_ref() else {
        return;
    };
    match old.sa_sigaction {
        os::SIG_IGN => (),
        os::SIG_DFL => {
            sigaction(sig, old, null_mut());
            os::raise(sig);
        }
        p if old.sa_flags & SA_SIGINFO != 0 => {
            let f: extern "C" fn(i32, *mut SigInfo, *mut c_void) = core::mem::transmute(p);
            f(sig, info, ctx)
        }
        p => {
            let f: extern "C" fn(i32) = core::mem::transmute(p);
            f(sig)
        }
    }
}

use state::{ActiveStack, Frame, State};
struct Slot {
    owned: AtomicBool,
    state: UnsafeCell<State>,
    active: ActiveStack,
}
// Each slot is exclusively owned by the thread holding its initial-exec
// pointer. Nested callbacks see a non-null regs and skip dispatch.
unsafe impl Sync for Slot {}
static SLOTS: [Slot; 1024] = [const {
    Slot {
        owned: AtomicBool::new(false),
        state: UnsafeCell::new(State::EMPTY),
        active: ActiveStack::new(),
    }
}; 1024];

unsafe fn claim(tls: *mut *mut Slot) -> *mut Slot {
    if (*tls).is_null() {
        for slot in &SLOTS {
            if slot
                .owned
                .compare_exchange(false, true, Acquire, Relaxed)
                .is_ok()
            {
                *tls = core::ptr::from_ref(slot).cast_mut();
                return *tls;
            }
        }
        EXHAUSTED.fetch_add(1, Relaxed);
    }
    *tls
}
unsafe fn release(tls: *mut *mut Slot) {
    if let Some(slot) = (*tls).as_ref() {
        let s = slot.state.get();
        if (*s).regs.is_null() && (*s).depth == 0 {
            *tls = null_mut();
            slot.owned.store(false, Release);
        }
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_trap_prepare() {
    let tls = bpftime_trap_tls(0).cast();
    claim(tls);
    release(tls);
}

pub(super) fn active_stack() -> Option<&'static ActiveStack> {
    let current = unsafe { *bpftime_trap_tls(0).cast::<*mut Slot>() };
    unsafe { current.as_ref() }.map(|slot| &slot.active)
}

pub(super) fn reset_slots() -> Option<&'static ActiveStack> {
    let current = active_stack();
    for slot in &SLOTS {
        if current.is_some_and(|stack| core::ptr::eq(stack, &slot.active)) {
            continue;
        }
        // The owner vanished at fork. Reinitialize before allowing reuse.
        unsafe { slot.state.get().write(State::EMPTY) };
        slot.active.clear();
        slot.owned.store(false, Release);
    }
    current
}

unsafe fn current() -> Option<*mut State> {
    let slot = (*bpftime_trap_tls(0).cast::<*mut Slot>()).as_ref()?;
    let s = slot.state.get();
    (!(*s).regs.is_null()).then_some(s)
}
unsafe extern "C" fn replace(_: u64, value: u64) {
    if let Some(s) = current() {
        (*s).replacement = Some(value)
    }
}

pub(super) unsafe extern "C" fn helpers(_: Ptr, reg: Register, state: Ptr) -> i32 {
    register_helpers(reg, state, [arg, ret, retval])
}
unsafe extern "C" fn arg(ctx: u64, n: u64, out: u64, a: u64, b: u64) -> u64 {
    get_arg(ctx, n as u32, out as *mut u64, a, b)
}
unsafe extern "C" fn ret(ctx: u64, out: u64, a: u64, b: u64, c: u64) -> u64 {
    get_ret(ctx, out as *mut u64, a, b, c)
}
#[export_name = "bpftime_trap_get_func_arg"]
pub(crate) unsafe extern "C" fn get_arg(_: u64, n: u32, out: *mut u64, _: u64, _: u64) -> u64 {
    if let Some(value) = current().and_then(|s| arch::arg(&*(*s).regs, n as usize)) {
        out.write(value);
        return 0;
    }
    -os::EINVAL as u64
}
#[export_name = "bpftime_trap_get_func_ret"]
unsafe extern "C" fn get_ret(_: u64, out: *mut u64, _: u64, _: u64, _: u64) -> u64 {
    if let Some(s) = current().filter(|&s| (*s).returning) {
        out.write(arch::retval(&*(*s).regs));
        return 0;
    }
    -os::EOPNOTSUPP as u64
}
#[export_name = "bpftime_trap_get_retval"]
unsafe extern "C" fn retval(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    current()
        .filter(|&s| (*s).returning)
        .map_or(-os::EOPNOTSUPP as u64, |s| arch::retval(&*(*s).regs))
}

// Do not hold an exclusive reference to the thread state across a callback:
// helpers and nested traps can access it on the same stack.
unsafe fn run(site: &Site, uc: &mut UContext, slot: &Slot, ip: usize, returning: bool) {
    let s = slot.state.get();
    if !(*s).regs.is_null() {
        return;
    }
    let r = &mut uc.regs;
    let regs = arch::snapshot(r, ip);
    (*s).regs = &regs;
    (*s).returning = returning;
    (*s).replacement = None;
    let mut watch_return = false;
    for e in entries(site) {
        if e.kind == RETURN && !returning {
            watch_return |= e.enabled.load(SeqCst);
            continue;
        }
        if returning && e.kind != RETURN {
            continue;
        }
        if !slot.active.enter(e) {
            continue;
        }
        if e.enabled.load(SeqCst) {
            let rc = if e.kind >= OVERRIDE {
                bpftime_trap_invoke(e.callback, &regs, 0, Some(replace), e.kind == REPLACE)
            } else {
                bpftime_trap_invoke(e.callback, &regs, site.code.addr, None, false)
            };
            if rc < 0 {
                FAILURES.fetch_add(1, Relaxed);
            }
        }
        slot.active.leave(e);
    }
    if watch_return
        && (*s).push(Frame {
            function: site.code.addr,
            ret: *arch::ra(r),
            sp: arch::sp(r),
        })
    {
        *arch::ra(r) = TRAMPOLINE.load(Acquire) as u64;
    }
    (*s).regs = null();
}

unsafe fn returned(uc: &mut UContext, slot: *mut Slot) {
    let Some(slot) = slot.as_ref() else { return };
    let s = slot.state.get();
    let r = &mut uc.regs;
    if let Some(frame) = (*s).pop(arch::sp(r)) {
        arch::set_pc(r, frame.ret as usize);
        if let Some(site) = sites().find(|site| site.code.addr == frame.function) {
            run(site, uc, slot, frame.ret as usize, true);
        }
    }
}

unsafe fn hit(site: &Site, uc: &mut UContext, tls: *mut *mut Slot) {
    let code = &site.code;
    if let Some(slot) = claim(tls).as_ref() {
        let s = slot.state.get();
        if (*s).regs.is_null() {
            run(site, uc, slot, code.addr, false);
            if let Some(value) = (*s).replacement {
                let ret = *arch::ra(&mut uc.regs);
                arch::finish(&mut uc.regs, value, ret);
                return;
            }
        }
    }
    if code.slot != 0 {
        arch::set_pc(&mut uc.regs, code.slot)
    }
    #[cfg(target_arch = "riscv64")]
    if code.insn.emulate {
        arch::emulate(&mut uc.regs, code.insn, code.addr)
    }
}

unsafe extern "C" fn on_trap(sig: i32, info: *mut SigInfo, ctx: *mut c_void) {
    let tls = bpftime_trap_tls(1).cast::<*mut Slot>();
    let uc = &mut *ctx.cast::<UContext>();
    let pc = arch::pc(&uc.regs);
    if !info.is_null() && (*info).si_code <= 0 {
        forward(sig, info, ctx);
    } else if pc == TRAMPOLINE.load(Acquire) {
        returned(uc, *tls);
    } else if let Some(site) = sites().find(|site| {
        let c = &site.code;
        pc == c.addr || (c.slot != 0 && pc == c.slot + c.insn.len)
    }) {
        if site.code.addr == pc {
            hit(site, uc, tls)
        } else {
            arch::set_pc(&mut uc.regs, site.code.addr + site.code.insn.len)
        }
    } else {
        forward(sig, info, ctx);
    }
    release(tls);
    bpftime_trap_tls(-1);
}

#[test]
fn fork_reclaims_sibling_slots() {
    use super::tests::{_exit, fork, wait_for_child};
    let _registry = REGISTRY.lock().unwrap();
    let addr = probes::add_one as *const () as usize;
    probes::arm(addr, ENTRY, probes::count);
    // Hold the whole pool on the parent thread without spawning 1024 threads.
    let mut held = [null_mut(); SLOTS.len()];
    for tls in &mut held {
        assert!(!unsafe { claim(tls) }.is_null());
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
                && SLOTS.iter().all(|slot| !slot.owned.load(Relaxed));
            _exit(i32::from(!ok));
        }
        wait_for_child(pid);
    })
    .join()
    .unwrap();
    for tls in &mut held {
        assert!(unsafe { (**tls).owned.load(Relaxed) });
        unsafe { release(tls) };
    }
    probes::detach(addr, ENTRY);
}
