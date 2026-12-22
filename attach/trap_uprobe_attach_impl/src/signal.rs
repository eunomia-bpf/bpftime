// SPDX-License-Identifier: MIT
use super::*;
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
        TRAMPOLINE.store(patch::slot(None)?, Release);
    }
    let old = disposition()?;
    let handler = on_trap as *const () as usize;
    if old.sa_sigaction == handler {
        return Ok(());
    }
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

// Only the owning thread accesses the cells. Nested callbacks see a
// non-null regs pointer and skip dispatch.
struct Slots([Slot; 1024]);
unsafe impl Sync for Slots {}
static SLOTS: Slots = Slots([const { Slot::new() }; 1024]);

include!("../../common/callback.rs");
core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    ".balign 8",
    "trap_slot: .zero 8",
    ".popsection"
);
/// # Safety
/// Balance depth changes on the same thread.
unsafe fn tls_slot(delta: i32) -> *mut Ptr {
    let state = bpftime_callback_state();
    (*state).signal_depth = (*state).signal_depth.wrapping_add_signed(delta);
    tls!("trap_slot", Ptr)
}
type Replace = unsafe extern "C" fn(u64, u64);
/// # Safety
/// Supply the live callback record and registers of the active trap.
unsafe fn invoke(
    cb: Ptr,
    regs: *const arch::Regs,
    ip: usize,
    replace: Option<Replace>,
    use_result: bool,
) -> i32 {
    unsafe extern "C" fn set(data: Ptr, ctx: u64, value: u64) {
        (*data.cast::<Replace>())(ctx, value)
    }
    let Some(state) = enter() else {
        return 0;
    };
    let cb = &*cb.cast::<Call>();
    let addr = &raw mut (*state).ip;
    let saved = addr.replace(ip);
    let slot = &raw mut (*state).override_cb;
    let old = slot.replace(Override {
        set: replace.map(|_| set as _),
        data: (&raw const replace).cast_mut().cast(),
    });
    let mut result = 0;
    let rc = (cb.0)(cb.1, regs.cast_mut().cast(), cb.2, &mut result);
    if use_result && rc >= 0 {
        if let Some(f) = replace {
            f(0, result);
        }
    }
    slot.write(old);
    *addr = saved;
    (*state).depth = 0;
    rc
}

// The initial-exec slot is one nullable pointer. Nested signals may
// access it too, so never borrow its contents exclusively.
type Tls = Cell<Option<&'static Slot>>;

#[forbid(unsafe_code)]
fn claim(tls: &Tls) -> Option<&'static Slot> {
    tls.get().or_else(|| {
        for slot in &SLOTS.0 {
            let claimed = slot.owned.compare_exchange(false, true, Acquire, Relaxed);
            if claimed.is_ok() {
                tls.set(Some(slot));
                return Some(slot);
            }
        }
        EXHAUSTED.fetch_add(1, Relaxed);
        None
    })
}
#[forbid(unsafe_code)]
fn release(tls: &Tls) {
    if let Some(slot) = tls.get().filter(|s| s.idle()) {
        tls.set(None);
        slot.owned.store(false, Release);
    }
}

#[no_mangle]
extern "C" fn bpftime_trap_prepare() {
    let tls = unsafe { &*tls_slot(0).cast::<Tls>() };
    claim(tls);
    release(tls);
}

pub(super) fn current() -> Option<&'static Slot> {
    unsafe { (*tls_slot(0).cast::<Tls>()).get() }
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

extern "C" fn replace(_: u64, value: u64) {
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
    let value = current().and_then(|s| arch::arg(s.regs.get().as_ref()?, n as usize));
    value.map_or(-os::EINVAL as u64, |v| {
        out.write(v);
        0
    })
}
#[export_name = "bpftime_trap_get_func_ret"]
unsafe extern "C" fn get_ret(_: u64, out: *mut u64, _: u64, _: u64, _: u64) -> u64 {
    return_value().map_or(-os::EOPNOTSUPP as u64, |v| {
        out.write(v);
        0
    })
}
#[export_name = "bpftime_trap_get_retval"]
extern "C" fn retval(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    return_value().unwrap_or(-os::EOPNOTSUPP as u64)
}

unsafe fn run(site: &Site, r: &mut arch::Gprs, s: &Slot, ret: Option<usize>) -> Option<u64> {
    if !s.regs.get().is_null() {
        return None;
    }
    let returning = ret.is_some();
    let regs = arch::snapshot(r, ret.unwrap_or(site.code.addr));
    s.regs.set(&regs);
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
            let rc = if e.kind >= OVERRIDE {
                invoke(e.callback, &regs, 0, Some(replace), e.kind == REPLACE)
            } else {
                invoke(e.callback, &regs, site.code.addr, None, false)
            };
            if rc < 0 {
                FAILURES.fetch_add(1, Relaxed);
            }
        }
        s.leave(e);
    }
    if watch_return
        && s.push(Frame {
            function: site.code.addr,
            ret: *arch::ra(r),
            sp: arch::sp(r),
        })
    {
        *arch::ra(r) = TRAMPOLINE.load(Acquire) as u64;
    }
    let value = s.replacement.get();
    s.regs.set(null());
    value
}

#[forbid(unsafe_code)]
fn resume(code: &Code, r: &mut arch::Gprs) {
    if code.slot != 0 {
        arch::set_pc(r, code.slot)
    }
    #[cfg(target_arch = "riscv64")]
    if code.insn.emulate {
        arch::emulate(r, code.insn, code.addr)
    }
}

unsafe extern "C" fn on_trap(sig: i32, info: *mut SigInfo, ctx: *mut c_void) {
    let tls = &*tls_slot(1).cast::<Tls>();
    let r = &mut (*ctx.cast::<UContext>()).regs;
    let pc = arch::pc(r);
    if !info.is_null() && (*info).si_code <= 0 {
        forward(sig, info, ctx);
    } else if pc == TRAMPOLINE.load(Acquire) {
        if let Some(slot) = tls.get() {
            if let Some(frame) = slot.pop(arch::sp(r)) {
                arch::set_pc(r, frame.ret as usize);
                if let Some(site) = find_site(frame.function) {
                    run(site, r, slot, Some(frame.ret as usize));
                }
            }
        }
    } else if let Some(site) = sites().find(|site| {
        let c = &site.code;
        pc == c.addr || (c.slot != 0 && pc == c.slot + c.insn.len)
    }) {
        let code = &site.code;
        if code.addr != pc {
            arch::set_pc(r, code.addr + code.insn.len)
        } else if let Some(value) = claim(tls).and_then(|slot| run(site, r, slot, None)) {
            let ret = *arch::ra(r);
            arch::finish(r, value, ret);
        } else {
            resume(code, r);
        }
    } else {
        forward(sig, info, ctx);
    }
    release(tls);
    tls_slot(-1);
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
