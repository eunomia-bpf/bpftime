// SPDX-License-Identifier: MIT
use super::platform;
use crate::TaskStruct;
use core::mem::{replace, DropGuard};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering::*};
use core::{cell::*, ffi::*, ptr::*};

pub(crate) const SUPPORTED: bool = cfg!(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
));
pub fn tp() -> u64 {
    #[cfg(target_os = "linux")]
    unsafe {
        let p: u64;
        #[cfg(target_arch = "x86_64")]
        core::arch::asm!("mov {}, fs:[0]",out(reg)p,options(readonly,nostack));
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("mrs {}, tpidr_el0",out(reg)p,options(nomem,nostack));
        #[cfg(target_arch = "riscv64")]
        core::arch::asm!("mv {}, tp",out(reg)p,options(nomem,nostack));
        p
    }
    #[cfg(target_os = "macos")]
    {
        0
    }
}

pub(crate) const SIZE: usize = 65536;
// Callers also load register words directly at stack + 4096.
#[repr(align(65536))]
struct Stack([u64; SIZE / 8]);
static STACK: Stack = Stack([0; SIZE / 8]);
pub static ZERO_STACK: &[u64; SIZE / 8] = &STACK.0;

// C layout in attach_callback.h.
record! { Callbacks { ip: usize, depth: u32, suppressed: bool, generation: u64, signal_depth: u32 } }
// Per-field cells keep `#[repr(C)]` ABI without signal-handler RMW races on `signal_depth`.
#[repr(C)]
pub(crate) struct CallbackCells {
    pub ip: Cell<usize>,
    pub depth: Cell<u32>,
    pub suppressed: Cell<bool>,
    pub generation: Cell<u64>,
    pub signal_depth: Cell<u32>,
}
const _: () = assert!(size_of::<CallbackCells>() == size_of::<Callbacks>());

pub(crate) struct Process {
    pub pid: AtomicU32,
    pub host_pid: AtomicU32,
    pub comm: AtomicPtr<c_char>,
    #[cfg(any(test, target_os = "linux"))]
    pub path: UnsafeCell<[u8; 4097]>,
    pub cgroup: AtomicU64,
    pub dev: AtomicU64,
    pub ino: AtomicU64,
    pub fork_gen: AtomicU32,
    pub fork_ready: AtomicBool,
}
// Only the winner of the comm claim writes path, before publishing the basename.
unsafe impl Sync for Process {}
pub(crate) static PROCESS: Process = unsafe { core::mem::zeroed() };
record!(PerfSample {
    pid: i32, tid: i32, fsbase: u64, stack_rsp: usize, stack_data: *const u8, stack_len: usize, comm: *const c_char, ktime_ns: u64,
    has_cookie: bool, attach_cookie: u64, func_ip: u64, task_flags: u32, nr_threads: u32,
}, Default);
#[cfg(target_os = "linux")]
record!(StackBounds {
    lo: usize,
    hi: usize
});
record!(ProbeWindow {
    base: usize = 0,
    len: usize = 0,
    prev: usize = 0,
    storage: [u8; 512] = [0; 512]
});
pub struct ThreadState {
    pub task: TaskStruct,
    pub signal: crate::btf::SignalStruct,
    pub sample: *const PerfSample,
    pub caller: u32,
    pub depth: u32,
    pub cache: *mut *const u8,
    pub(crate) host_tid: AtomicU32,
    pub(crate) random: u64,
    pub(crate) pushing: bool,
    pub(crate) window: *mut ProbeWindow,
    #[cfg(target_os = "linux")]
    pub(crate) stack: StackBounds,
    pub iter: *mut u8,
    pub dlopen_state: usize,
}
pub(crate) type CallbackCtx = (*const (), Option<fn() -> core::any::TypeId>);
pub(crate) struct Local {
    pub(crate) helpers: UnsafeCell<ThreadState>,
    scratch: UnsafeCell<i32>,
    execution: platform::Tls,
    pub(crate) callbacks: CallbackCells,
    pub(crate) ctx: Cell<CallbackCtx>,
    override_val: Cell<(u8, u64)>,
    pub(crate) leases: AtomicPtr<c_void>,
    pub(crate) fork: Cell<(bool, bool)>,
}
pub(crate) struct ThreadSlot {
    pub(crate) owner: AtomicU64,
    state: UnsafeCell<Local>,
}
// Only the winning thread may access state until it exits. Zero is unowned.
unsafe impl Sync for ThreadSlot {}
pub(crate) static THREADS: [ThreadSlot; 16384] = [const { unsafe { core::mem::zeroed() } }; 16384];

// A fresh TLS guard distinguishes a recycled thread pointer from a nested
// callback. A signal interrupting the initial claim must skip tracing.
// The hidden initial-exec TLS symbol `bpftime_guard` is compiled by build.rs.
#[inline]
pub(crate) fn slot() -> Option<(&'static Local, &'static AtomicU64)> {
    // Only this thread and its signal handlers see the aligned TLS word.
    let guard = unsafe { &*crate::tls!("bpftime_guard", AtomicPtr<ThreadSlot>) };
    let p = match guard.load(Acquire) {
        p if p.is_null() => claim(guard),
        p => p,
    };
    // Only a claimed slot can be dereferenced, including after a lost claim.
    return_if!(p == dangling_mut(), None);
    let slot = unsafe { p.as_ref()? };
    Some((unsafe { &*slot.state.get() }, &slot.owner))
}

pub(crate) fn local() -> Option<&'static Local> {
    Some(slot()?.0)
}
#[cfg(target_os = "linux")]
fn next_owner(old: u64, tid: u32) -> u64 {
    ((old >> 32) + 1) << 32 | u64::from(tid)
}

// The guard is private to this thread and can only contain a slot it owns,
// null, or the in-progress/disabled sentinel.
#[cold]
fn claim(guard: &AtomicPtr<ThreadSlot>) -> *mut ThreadSlot {
    if let Err(p) = guard.compare_exchange(null_mut(), dangling_mut(), Acquire, Acquire) {
        return p;
    }
    let key = from_ref(guard) as usize;
    #[cfg(target_os = "linux")]
    let tid = super::os::tid();
    #[cfg(target_os = "linux")]
    return_if!(tid as i32 <= 0, null_mut());
    // Darwin claims by TLS address and leaves TID lookup lazy.
    let (before, after) = THREADS.split_at(((key >> 12) ^ (key >> 3)) % THREADS.len());
    for slot in after.iter().chain(before) {
        let old = slot.owner.load(Acquire);
        #[cfg(target_os = "linux")]
        // Only ESRCH proves death. Compare the generation too in case
        // another claimant recycled this TID during tgkill.
        let next = if old == 0 || (old as u32 != tid && super::os::thread_dead(old as u32)) {
            next_owner(old, tid)
        } else {
            continue;
        };
        #[cfg(target_os = "macos")]
        let next = if old == 0 || old == key as u64 {
            key as u64
        } else {
            continue;
        };
        if slot
            .owner
            .compare_exchange(old, next, AcqRel, Relaxed)
            .is_ok()
        {
            let p = slot.state.get();
            unsafe {
                p.write_bytes(0, 1);
                (*p).execution.init();
            }
            let slot_ptr = from_ref(slot).cast_mut();
            guard.store(slot_ptr, Release);
            return slot_ptr;
        }
    }
    // At live capacity, keep this guard disabled to avoid scanning on every event.
    null_mut()
}
#[cfg(all(
    test,
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) fn fill_slots() {
    let guards = [const { AtomicPtr::new(null_mut()) }; THREADS.len()];
    for guard in &guards {
        let Some(slot) = (unsafe { claim(guard).as_ref() }) else {
            panic!("early slot exhaustion");
        };
        unsafe { (*slot.state.get()).callbacks.depth.set(1) };
    }
    let exhausted = AtomicPtr::new(null_mut());
    assert!(claim(&exhausted).is_null());
    assert_eq!(exhausted.load(Acquire), dangling_mut());
}
pub fn tls() -> *mut ThreadState {
    local().map_or(null_mut(), |t| t.helpers.get())
}
pub fn current() -> u64 {
    return_if!(!SUPPORTED, 0);
    // The active callback owns both the task bytes and the optional sample.
    unsafe {
        return_if!((*crate::config_ptr()).external_btf, 0);
        let state = some_or_return!(tls().as_mut(), 0);
        let (id, sample) = (crate::identity(), state.sample.as_ref());
        let base = sample.map_or_else(tp, |ev| ev.fsbase);
        let (flags, threads) = sample.map_or((0, 0), |ev| (ev.task_flags, ev.nr_threads));
        state.signal.nr_threads = threads;
        let (task, sig) = (&mut state.task, from_ref(&state.signal) as usize);
        (task.pid, task.tgid, task.flags) = (id as u32, (id >> 32) as u32, flags);
        (task.thread.fsbase, task.thread.uw.tp_value) = (base, base);
        (task.stack, task.group_leader) = (ZERO_STACK.as_ptr() as usize, from_mut(task) as usize);
        task.signal = if threads != 0 { sig } else { 0 };
        crate::comm(task.comm.as_mut_ptr().cast(), 16);
        task.group_leader as u64
    }
}
pub fn execution() -> Option<&'static platform::Tls> {
    Some(&local()?.execution)
}
pub(crate) fn scratch() -> *mut i32 {
    local().map_or(null_mut(), |t| t.scratch.get())
}
pub(crate) fn active() -> bool {
    local().is_some_and(|loc| loc.callbacks.depth.get() != 0)
}
// Only the native fixture calls bpftime_enter_callback().
#[cfg_attr(all(test, map_fixtures), no_mangle)]
pub extern "C" fn bpftime_callback_state() -> *mut Callbacks {
    local().map_or(null_mut(), |loc| from_ref(&loc.callbacks).cast_mut().cast())
}
/// Run `f` inside the outermost callback guard, returning `Err(arg)` if already active.
pub fn with_callback<A, R>(arg: A, f: impl FnOnce(A) -> R) -> Result<R, A> {
    let off = super::process_attach_callbacks_suppressed.load(Acquire);
    let cb = &some_or_return!((!off).then(local).flatten(), Err(arg)).callbacks;
    return_if!(cb.suppressed.get() || cb.depth.get() != 0, Err(arg));
    cb.depth.set(1);
    cb.generation.set(cb.generation.get().wrapping_add(1));
    let out = f(arg);
    cb.depth.set(0);
    Ok(out)
}
pub(crate) fn edit_tls<R>(edit: impl FnOnce(&mut ThreadState) -> R) -> Option<R> {
    // SAFETY: `tls()` returns this thread's exclusive `ThreadState`; callers only swap fields.
    Some(edit(unsafe { tls().as_mut() }?))
}
pub type IterSlot<'a> = (&'a mut [u8], &'a mut usize, [u64; 2]);
/// Bind a stack-local iterator buffer for `run` and pass its token ID.
pub fn with_iter_buf<R>(slot: &mut IterSlot<'_>, run: impl FnOnce(u64) -> R) -> Option<R> {
    let ptr = from_mut(slot).cast();
    let prev = edit_tls(|st| (replace(&mut st.sample, null()), replace(&mut st.iter, ptr)))?;
    let _guard = DropGuard::new(prev, |old| _ = edit_tls(|st| (st.sample, st.iter) = old));
    Some(run(ptr as u64))
}
/// Borrow the active thread-local iterator buffer exclusively (rejecting reentrant calls).
pub fn with_active_iter<R>(run: impl FnOnce(u64, &mut IterSlot<'_>) -> R) -> Option<R> {
    let busy = without_provenance_mut(1);
    let ptr = edit_tls(|st| (st.iter.addr() > 1).then(|| replace(&mut st.iter, busy)))??;
    let _guard = DropGuard::new(ptr, |old| _ = edit_tls(|st| st.iter = old));
    let slot = unsafe { ptr.cast::<IterSlot<'_>>().as_mut() }?;
    Some(run(ptr as u64, slot))
}
pub fn with_callback_context<C: 'static, R>(f: impl FnOnce(&C) -> R) -> Option<R> {
    let (ptr, tag) = local()?.ctx.get();
    // SAFETY: `invoke_scoped` installs `(ptr, TypeId::of::<C>)` only for the live borrow of `&C`.
    (tag?() == core::any::TypeId::of::<C>()).then(|| f(unsafe { &*ptr.cast::<C>() }))
}
pub fn set_override(value: u64) -> i32 {
    let slot = local().filter(|loc| loc.override_val.get().0 != 0);
    let loc = some_or_return!(slot, -super::EINVAL as i32);
    loc.override_val.set((2, value));
    0
}
pub fn with_override(run: impl FnOnce()) -> Option<u64> {
    let t = local()?;
    let prev = t.override_val.replace((1, 0));
    run();
    let (tag, val) = t.override_val.replace(prev);
    (tag == 2).then_some(val)
}
/// Return the previous suppression flag for restoration after loading.
pub fn suppress_callbacks(value: bool) -> bool {
    local().is_none_or(|loc| loc.callbacks.suppressed.replace(value))
}
// Called only by the child fork handler.
/// # Safety
/// Called only by the child fork handler while the child is single-threaded.
pub(crate) unsafe fn reset_identity() {
    // The survivor keeps its active callback, execution scope and pinned frames.
    let _ = [&PROCESS.pid, &PROCESS.host_pid].map(|a| a.store(0, Relaxed));
    let _ = [&PROCESS.cgroup, &PROCESS.ino, &PROCESS.dev].map(|a| a.store(0, Relaxed));
    PROCESS.comm.store(null_mut(), Relaxed);
    PROCESS.fork_gen.fetch_add(1, Relaxed);
    // Do not claim a parent's slot just to discard it.
    let guard = unsafe { &*crate::tls!("bpftime_guard", AtomicPtr<ThreadSlot>) };
    let survivor = guard.load(Acquire);
    for slot in &THREADS {
        let old = slot.owner.load(Relaxed);
        if eq(slot, survivor) {
            unsafe { (*slot.state.get()).helpers.get().write_bytes(0, 1) };
            #[cfg(target_os = "linux")]
            slot.owner.store(next_owner(old, super::os::tid()), Relaxed);
        } else if old != 0 {
            slot.owner.store(0, Relaxed);
        }
    }
    let _ = guard.compare_exchange(dangling_mut(), null_mut(), Release, Relaxed);
}
