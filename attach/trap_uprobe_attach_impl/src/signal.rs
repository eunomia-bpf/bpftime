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

pub(super) fn install(writer: &mut Writer) -> Result<(), i32> {
    if TRAMPOLINE.load(Relaxed) == 0 {
        TRAMPOLINE.store(patch::slot(patch::page_size()?, None)?.leak(), Release);
    }
    let old = disposition()?;
    let mut action = SigAction::default();
    action.sa_sigaction = on_trap as *const () as usize;
    return_if!(old.sa_sigaction == action.sa_sigaction, Ok(()));
    action.sa_flags = SA_SIGINFO | SA_NODEFER | SA_RESTART;
    PREVIOUS.store(from_ref(writer.retain(old)?).cast_mut(), Release);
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
// Only touch individual TLS fields. No exclusive borrow spans the callback.
struct Callback(*mut Callbacks, usize, Override);
impl Drop for Callback {
    fn drop(&mut self) {
        let state = self.0;
        unsafe {
            core::ptr::swap(&raw mut (*state).override_cb, &mut self.2);
            (*state).ip = self.1;
            (*state).depth = 0;
        }
    }
}

fn invoke(reader: &state::Reader, regs: &Cell<arch::Regs>, ip: usize) {
    let e = reader.1;
    return_if!(!e.enabled.load(SeqCst));
    let Some(p) = (unsafe { enter() }) else {
        return;
    };
    let cb = Override {
        set: (e.kind >= OVERRIDE).then_some(replace),
        data: null_mut(),
    };
    let _callback = unsafe {
        let saved = (&raw mut (*p).ip).replace(ip);
        Callback(p, saved, (&raw mut (*p).override_cb).replace(cb))
    };
    let (run, data, size) = e.callback;
    let mut result = 0;
    // The enabled reader pins callback data until both guards unwind.
    let rc = unsafe { run(data, regs.as_ptr().cast(), size, &mut result) };
    if e.kind == REPLACE && rc >= 0 {
        replace(null_mut(), 0, result);
    }
    #[cfg(test)]
    if rc < 0 {
        FAILURES.fetch_add(1, Relaxed);
    }
}

// The initial-exec word is null or points into the static slot pool.
#[repr(transparent)]
struct Tls(AtomicPtr<Slot>);

impl Tls {
    // The initial-exec address survives fork, including while a slot is
    // claimed but not yet published, or unpublished but not yet released.
    fn key(&self) -> usize {
        from_ref(self).addr()
    }

    fn reserve(&self, slot: &Slot) -> bool {
        slot.owner
            .compare_exchange(0, self.key(), Acquire, Relaxed)
            .is_ok()
    }

    fn get(&self) -> Option<&'static Slot> {
        unsafe { self.0.load(Relaxed).as_ref() }
    }

    fn publish(&self, slot: &'static Slot) -> Option<&'static Slot> {
        // A nested trap may have published first. Never overwrite its
        // slot, even temporarily: another signal could see the loser.
        let ptr = from_ref(slot).cast_mut();
        compiler_fence(SeqCst);
        let published = self.0.compare_exchange(null_mut(), ptr, Relaxed, Relaxed);
        compiler_fence(SeqCst);
        if published.is_err() {
            slot.owner.store(0, Release);
            return self.get();
        }
        Some(slot)
    }
}

fn claim(tls: &Tls) -> Option<&'static Slot> {
    let current = tls.get();
    return_if!(current.is_some(), current);
    for slot in &SLOTS.0 {
        if tls.reserve(slot) {
            return tls.publish(slot);
        }
    }
    #[cfg(test)]
    EXHAUSTED.fetch_add(1, Relaxed);
    None
}

// Return true if we observed empty TLS, false for a live callback or return.
fn release(tls: &Tls) -> bool {
    // A nested trap can leave another idle slot after we clear this one.
    while let Some(slot) = tls.get() {
        return_if!(!slot.idle(), false);
        tls.0.store(null_mut(), Relaxed);
        compiler_fence(SeqCst);
        #[cfg(test)]
        if INTERRUPT_RELEASE.swap(false, Relaxed) {
            interrupt_release(tls, slot);
        }
        slot.owner.store(0, Release);
    }
    true
}

pub(super) fn current() -> Option<&'static Slot> {
    unsafe { (*tls!("trap_slot", Tls)).get() }
}

pub(super) fn reset_slots() -> Option<&'static Slot> {
    let tls = unsafe { &*tls!("trap_slot", Tls) };
    for slot in &SLOTS.0 {
        let owner = slot.owner.load(Relaxed);
        // Take only vanished threads' slots. A nested fork can interrupt
        // this scan and make a previously occupied slot available again.
        if owner != 0
            && owner != tls.key()
            && slot
                .owner
                .compare_exchange(owner, tls.key(), Acquire, Relaxed)
                .is_ok()
        {
            slot.reset();
        }
    }
    tls.get()
}

extern "C" fn replace(_: Ptr, _: u64, value: u64) {
    if let Some(slot) = current().filter(|s| s.regs.get().is_some()) {
        slot.replacement.set(Some(value))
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

unsafe fn run(site: &Site, r: &mut arch::Gprs, s: &Slot, ret: Option<usize>) -> bool {
    return_if!(s.regs.get().is_some(), false);
    let returning = ret.is_some();
    let addr = site.code.addr;
    let regs = Cell::new(arch::snapshot(r, ret.unwrap_or(addr)));
    s.regs.set(NonNull::new(regs.as_ptr()));
    s.returning.set(returning);
    s.replacement.set(None);
    let mut watch_return = false;
    for e in entries(site) {
        if e.kind == RETURN && !returning {
            watch_return |= e.enabled.load(SeqCst);
        } else if !returning || e.kind == RETURN {
            if let Some(reader) = s.enter(e) {
                invoke(&reader, &regs, addr);
            }
        }
    }
    let value = s.replacement.get();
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
    value.is_some()
}

struct Trap<'a>(&'a Tls, NonNull<Callbacks>);
impl<'a> Trap<'a> {
    fn enter(tls: &'a Tls) -> Option<Self> {
        let state = NonNull::new(bpftime_callback_state())?;
        // A signal can interrupt a shared borrow of the callback state.
        unsafe { (*state.as_ptr()).signal_depth.fetch_add(1, Relaxed) };
        compiler_fence(SeqCst);
        Some(Self(tls, state))
    }
}
impl Drop for Trap<'_> {
    fn drop(&mut self) {
        let depth = unsafe { &(*self.1.as_ptr()).signal_depth };
        loop {
            // Keep nested drops from releasing a slot during claim or release.
            let drained = depth.load(Relaxed) == 1 && release(self.0);
            compiler_fence(SeqCst);
            depth.fetch_sub(1, Relaxed);
            // A trap between the last empty check and decrement still saw
            // depth one. Re-enter before inspecting any newly published slot.
            compiler_fence(SeqCst);
            if !drained || self.0.get().is_none() {
                break;
            }
            depth.fetch_add(1, Relaxed);
            compiler_fence(SeqCst);
        }
    }
}

unsafe extern "C" fn on_trap(sig: i32, info: *mut SigInfo, ctx: Ptr) {
    let tls = unsafe { &*tls!("trap_slot", Tls) };
    let trap = Trap::enter(tls);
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
            if let Some(site) = find_site(frame.function) {
                unsafe { run(site, r, slot, Some(ret)) };
            }
            return;
        }
        if let Some(site) = sites().find(|site| site.code.matches(pc)) {
            let code = &site.code;
            if code.addr != pc {
                arch::set_pc(r, code.addr + code.insn.len)
            } else if trap.is_none()
                || !claim(tls).is_some_and(|s| unsafe { run(site, r, s, None) })
            {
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
fn fork_preserves_unpublished_claim() {
    use super::tests::{_exit, fork, wait_for_child};
    let _registry = REGISTRY.lock().unwrap();
    ensure_fork_reset().unwrap();
    let tls = unsafe { &*tls!("trap_slot", Tls) };
    let _outer = Trap::enter(tls).unwrap();
    let slot = &SLOTS.0[0];
    assert!(tls.reserve(slot));
    let pid = unsafe { fork() };
    if pid == 0 {
        let other = Tls(AtomicPtr::new(null_mut()));
        let ok = claim(&other).is_some_and(|s| !core::ptr::eq(s, slot))
            && tls.publish(slot).is_some_and(|s| core::ptr::eq(s, slot));
        unsafe { _exit(i32::from(!ok)) };
    }
    tls.publish(slot).unwrap();
    wait_for_child(pid);
}

#[test]
fn interrupted_claim_keeps_nested_slot() {
    let _registry = REGISTRY.lock().unwrap();
    let tls = Tls(AtomicPtr::new(null_mut()));
    let outer = Trap::enter(&tls).unwrap();
    // Interrupt after claiming the extra slot but before publishing it.
    let extra = &SLOTS.0[0];
    assert!(tls.reserve(extra));
    let nested = Trap::enter(&tls).unwrap();
    let first = claim(&tls).unwrap();
    drop(nested);
    assert!(core::ptr::eq(tls.publish(extra).unwrap(), first));
    assert!(core::ptr::eq(tls.get().unwrap(), first));
    assert_eq!(first.owner.load(Relaxed), tls.key());
    assert_eq!(extra.owner.load(Relaxed), 0);
    drop(outer);
}

#[cfg(test)]
static INTERRUPT_RELEASE: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
fn interrupt_release(tls: &Tls, slot: &Slot) {
    assert_eq!(
        unsafe { (*bpftime_callback_state()).signal_depth.load(Relaxed) },
        1
    );
    let nested = Trap::enter(tls).unwrap();
    let fresh = claim(tls).unwrap();
    assert!(!core::ptr::eq(slot, fresh));
    drop(nested);
    assert_eq!(fresh.owner.load(Relaxed), tls.key());
}

#[test]
fn nested_trap_keeps_slot_until_outer_drop() {
    let _registry = REGISTRY.lock().unwrap();
    let tls = Tls(AtomicPtr::new(null_mut()));
    let outer = Trap::enter(&tls).unwrap();
    let depth = unsafe { &(*outer.1.as_ptr()).signal_depth };
    let slot = claim(&tls).unwrap();
    // Interrupt after claim, before run publishes the register snapshot.
    drop(Trap::enter(&tls).unwrap());
    assert_eq!(depth.load(Relaxed), 1);
    assert!(core::ptr::eq(tls.get().unwrap(), slot));
    assert_eq!(slot.owner.load(Relaxed), tls.key());
    INTERRUPT_RELEASE.store(true, Relaxed);
    drop(outer);
    assert!(!INTERRUPT_RELEASE.load(Relaxed));
    assert_eq!(depth.load(Relaxed), 0);
    assert!(tls.get().is_none());
    assert!(SLOTS.0.iter().all(|s| s.owner.load(Relaxed) == 0));
}

#[test]
fn fork_reclaims_sibling_slots() {
    use super::tests::{_exit, fork, wait_for_child};
    let _registry = REGISTRY.lock().unwrap();
    let addr = address(probes::add_one);
    probes::arm(addr, ENTRY, probes::count);
    // Hold the whole pool on the parent thread without spawning 1024 threads.
    let held = [const { Tls(AtomicPtr::new(null_mut())) }; SLOTS.0.len()];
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
                && SLOTS.0.iter().all(|slot| slot.owner.load(Relaxed) == 0);
            _exit(i32::from(!ok));
        }
        wait_for_child(pid);
    })
    .join()
    .unwrap();
    for tls in &held {
        assert_eq!(tls.get().unwrap().owner.load(Relaxed), tls.key());
        release(tls);
    }
    probes::detach(addr, ENTRY);
}
