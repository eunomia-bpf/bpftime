// SPDX-License-Identifier: MIT
use super::*;
use core::cell::UnsafeCell;
use libc::{sigaction, siginfo_t, ucontext_t, SA_NODEFER, SA_RESTART, SA_SIGINFO, SIGTRAP};

static PREVIOUS: AtomicPtr<sigaction> = AtomicPtr::new(null_mut());
static TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);

pub(super) unsafe fn install() -> Result<(), i32> {
    if TRAMPOLINE.load(Relaxed) == 0 {
        TRAMPOLINE.store(patch::slot(None)?, Release);
    }
    let mut old: sigaction = core::mem::zeroed();
    if sigaction(SIGTRAP, null(), &mut old) != 0 {
        return Err(-libc::EIO);
    }
    let handler = on_trap as *const () as usize;
    if old.sa_sigaction == handler {
        return Ok(());
    }
    let mut action: sigaction = core::mem::zeroed();
    action.sa_sigaction = handler;
    action.sa_flags = SA_SIGINFO | SA_NODEFER | SA_RESTART;
    PREVIOUS.store(core::ptr::from_ref(retain(old)?).cast_mut(), Release);
    if sigaction(SIGTRAP, &action, null_mut()) != 0 {
        return Err(-libc::EIO);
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
    let mut current: sigaction = core::mem::zeroed();
    if !prev.is_null()
        && sigaction(SIGTRAP, null(), &mut current) == 0
        && current.sa_sigaction == on_trap as *const () as usize
    {
        sigaction(SIGTRAP, prev, null_mut());
    }
}

unsafe fn forward(sig: i32, info: *mut siginfo_t, ctx: *mut c_void) {
    let Some(old) = PREVIOUS.load(Acquire).as_ref() else {
        return;
    };
    match old.sa_sigaction {
        libc::SIG_IGN => (),
        libc::SIG_DFL => {
            sigaction(sig, old, null_mut());
            libc::raise(sig);
        }
        p if old.sa_flags & SA_SIGINFO != 0 => {
            let f: extern "C" fn(i32, *mut siginfo_t, *mut c_void) = core::mem::transmute(p);
            f(sig, info, ctx)
        }
        p => {
            let f: extern "C" fn(i32) = core::mem::transmute(p);
            f(sig)
        }
    }
}

#[derive(Clone, Copy)]
struct Frame {
    function: usize,
    ret: u64,
    sp: u64,
}
struct State {
    stack: [Frame; 128],
    depth: usize,
    regs: *const arch::Regs,
    returning: bool,
    replacement: Option<u64>,
}
struct Slot {
    owned: AtomicBool,
    state: UnsafeCell<State>,
}
// Each slot is exclusively owned by the thread holding its initial-exec
// pointer. Nested callbacks see a non-null regs and skip dispatch.
unsafe impl Sync for Slot {}
static SLOTS: [Slot; 1024] = [const {
    Slot {
        owned: AtomicBool::new(false),
        state: UnsafeCell::new(State {
            stack: [Frame {
                function: 0,
                ret: 0,
                sp: 0,
            }; 128],
            depth: 0,
            regs: null(),
            returning: false,
            replacement: None,
        }),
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

#[no_mangle]
unsafe extern "C" fn bpftime_trap_get_func_arg(
    _: u64,
    n: u32,
    out: *mut u64,
    _: u64,
    _: u64,
) -> u64 {
    if let Some(value) = current().and_then(|s| arch::arg(&*(*s).regs, n as usize)) {
        out.write(value);
        return 0;
    }
    -libc::EINVAL as u64
}
#[no_mangle]
unsafe extern "C" fn bpftime_trap_get_func_ret(
    _: u64,
    out: *mut u64,
    _: u64,
    _: u64,
    _: u64,
) -> u64 {
    if let Some(s) = current().filter(|&s| (*s).returning) {
        out.write(arch::retval(&*(*s).regs));
        return 0;
    }
    -libc::EOPNOTSUPP as u64
}
#[no_mangle]
unsafe extern "C" fn bpftime_trap_get_retval(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    current()
        .filter(|&s| (*s).returning)
        .map_or(-libc::EOPNOTSUPP as u64, |s| arch::retval(&*(*s).regs))
}

// Do not hold an exclusive reference to the thread state across a callback:
// helpers and nested traps can access it on the same stack.
unsafe fn run(site: &Site, uc: &mut ucontext_t, s: *mut State, ip: usize, returning: bool) {
    if !(*s).regs.is_null() {
        return;
    }
    let r = arch::regs(uc);
    let regs = arch::snapshot(r, ip);
    (*s).regs = &regs;
    (*s).returning = returning;
    (*s).replacement = None;
    let mut watch_return = false;
    for e in entries(site) {
        if e.kind == RETURN && !returning {
            watch_return = true;
            continue;
        }
        if returning && e.kind != RETURN {
            continue;
        }
        e.active.fetch_add(1, SeqCst);
        if e.enabled.load(SeqCst) {
            let rc = if e.kind == OVERRIDE {
                bpftime_trap_invoke(e.callback, &regs, 0, Some(replace))
            } else {
                bpftime_trap_invoke(e.callback, &regs, site.code.addr, None)
            };
            if rc < 0 {
                FAILURES.fetch_add(1, Relaxed);
            }
        }
        e.active.fetch_sub(1, SeqCst);
    }
    if watch_return {
        let depth = (*s).depth;
        let stack = &mut (*s).stack;
        if let Some(frame) = stack.get_mut(depth) {
            *frame = Frame {
                function: site.code.addr,
                ret: *arch::ra(r),
                sp: arch::sp(r),
            };
            (*s).depth = depth + 1;
            *arch::ra(r) = TRAMPOLINE.load(Acquire) as u64;
        }
    }
    (*s).regs = null();
}

unsafe fn returned(uc: &mut ucontext_t, slot: *mut Slot) {
    let Some(slot) = slot.as_ref() else { return };
    let s = slot.state.get();
    let r = arch::regs(uc);
    while (*s).depth > 0 {
        (*s).depth -= 1;
        let stack = &(*s).stack;
        let Some(frame) = stack.get((*s).depth).copied() else {
            return;
        };
        if frame.sp + 8 < arch::sp(r) {
            continue;
        }
        arch::set_pc(r, frame.ret as usize);
        if let Some(site) = sites().find(|site| site.code.addr == frame.function) {
            run(site, uc, s, frame.ret as usize, true);
        }
        return;
    }
}

unsafe fn hit(site: &Site, uc: &mut ucontext_t, tls: *mut *mut Slot) {
    let code = &site.code;
    if let Some(slot) = claim(tls).as_ref() {
        let s = slot.state.get();
        if (*s).regs.is_null() {
            run(site, uc, s, code.addr, false);
            if let Some(value) = (*s).replacement {
                arch::finish(arch::regs(uc), value);
                return;
            }
        }
    }
    if code.slot != 0 {
        arch::set_pc(arch::regs(uc), code.slot)
    }
    #[cfg(target_arch = "riscv64")]
    if code.insn.emulate {
        arch::emulate(arch::regs(uc), code.insn, code.addr)
    }
}

unsafe extern "C" fn on_trap(sig: i32, info: *mut siginfo_t, ctx: *mut c_void) {
    let tls = bpftime_trap_tls(1).cast::<*mut Slot>();
    let uc = &mut *ctx.cast::<ucontext_t>();
    let pc = arch::pc(arch::regs(uc));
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
            arch::set_pc(arch::regs(uc), site.code.addr + site.code.insn.len)
        }
    } else {
        forward(sig, info, ctx);
    }
    release(tls);
    bpftime_trap_tls(-1);
}
