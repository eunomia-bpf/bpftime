// SPDX-License-Identifier: MIT
use super::{lock::Bss, platform};
use core::mem::{DropGuard, MaybeUninit};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering::*};
use core::{cell::*, ffi::*, ptr::*};

pub(crate) const MAX_THREADS: usize = 16384;

pub(crate) const SUPPORTED: bool = cfg!(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
));
pub fn tp() -> u64 {
    #[cfg(target_os = "linux")]
    unsafe {
        let base: u64;
        #[cfg(target_arch = "x86_64")]
        core::arch::asm!("mov {}, fs:[0]", out(reg) base, options(readonly, nostack));
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("mrs {}, tpidr_el0", out(reg) base, options(nomem, nostack));
        #[cfg(target_arch = "riscv64")]
        core::arch::asm!("mv {}, tp", out(reg) base, options(nomem, nostack));
        base
    }
    #[cfg(target_os = "macos")]
    0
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
record! { StackBounds { lo: usize, hi: usize }, Clone, Copy, Default }
record!(ProbeWindow {
    base: usize = 0,
    len: usize = 0,
    prev: usize = 0,
    dst_page: usize = 0,
    storage: [u8; 512] = [0; 512],
});
pub struct ThreadState {
    pub sample: Cell<*const PerfSample>,
    pub caller: Cell<u32>,
    pub depth: Cell<u32>,
    pub(crate) host_tid: AtomicU32,
    pub(crate) random: Cell<u64>,
    pub(crate) pushing: Cell<bool>,
    pub(crate) window: Cell<*mut ProbeWindow>,
    #[cfg(target_os = "linux")]
    pub(crate) stack: Cell<StackBounds>,
    pub iter: Cell<*mut u8>,
    pub cache: Cell<*const ()>,
    pub dlopen_state: Cell<usize>,
}
pub(crate) type CallbackCtx = (*const (), Option<fn() -> core::any::TypeId>);
pub(crate) struct Local {
    pub(crate) helpers: ThreadState,
    scratch: Cell<i32>,
    execution: platform::Tls,
    pub(crate) callbacks: CallbackCells,
    pub(crate) ctx: Cell<CallbackCtx>,
    override_val: Cell<(u8, u64)>,
    pub(crate) leases: AtomicPtr<c_void>,
    pub(crate) fork: Cell<(bool, bool)>,
}
pub(crate) struct ThreadSlot {
    pub(crate) owner: AtomicU64,
    state: Bss<MaybeUninit<Local>>,
}
// Only the winning thread may access state until it exits. Zero is unowned.
pub(crate) static THREADS: [ThreadSlot; MAX_THREADS] = [const {
    ThreadSlot {
        owner: AtomicU64::new(0),
        state: Bss::new(MaybeUninit::zeroed()),
    }
}; MAX_THREADS];

// A fresh TLS guard distinguishes a recycled thread pointer from a nested
// callback. A signal interrupting the initial claim must skip tracing.
// The hidden initial-exec TLS symbol `bpftime_guard` is compiled by build.rs.
#[inline(always)]
fn tls_guard() -> &'static AtomicPtr<ThreadSlot> {
    // Only this thread and its signal handlers see the aligned TLS word.
    unsafe { &*crate::tls!("bpftime_guard", AtomicPtr<ThreadSlot>) }
}
#[inline]
pub(crate) fn slot() -> Option<(&'static Local, &'static AtomicU64)> {
    let guard = tls_guard();
    let raw = guard.load(Acquire);
    // Only a claimed slot can be dereferenced, including after a lost claim.
    return_if!(raw == dangling_mut(), None);
    let entry = unsafe { raw.as_ref() }.or_else(|| claim(guard))?;
    Some((unsafe { &*entry.state.0.get().cast() }, &entry.owner))
}
#[inline]
pub(crate) fn slot_index() -> Option<usize> {
    let offset = (from_ref(slot()?.1) as usize).checked_sub(THREADS.as_ptr() as usize)?;
    Some(offset / size_of::<ThreadSlot>()).filter(|&idx| idx < THREADS.len())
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
fn claim(guard: &AtomicPtr<ThreadSlot>) -> Option<&'static ThreadSlot> {
    if let Err(prev) = guard.compare_exchange(Default::default(), dangling_mut(), Acquire, Acquire)
    {
        return_if!(prev == dangling_mut(), None);
        return unsafe { prev.as_ref() };
    }
    let key = from_ref(guard) as usize;
    #[cfg(target_os = "linux")]
    let tid = super::os::tid();
    #[cfg(target_os = "linux")]
    return_if!(tid as i32 <= 0, None);
    // Darwin claims by TLS address and leaves TID lookup lazy.
    let (before, after) = THREADS.split_at(((key >> 12) ^ (key >> 3)) % THREADS.len());
    for slot in after.iter().chain(before) {
        let old = slot.owner.load(Acquire);
        #[cfg(target_os = "linux")]
        // Only ESRCH proves death. Compare the generation too in case
        // another claimant recycled this TID during tgkill.
        let dead = || unsafe { crate::sys!(SYS_TGKILL, super::os::local_pid(), old as u32) };
        #[cfg(target_os = "linux")]
        let ok = old == 0 || (old as u32 != tid && dead() == -(super::abi::ESRCH as isize));
        #[cfg(target_os = "linux")]
        let next = next_owner(old, tid);
        #[cfg(target_os = "macos")]
        let (ok, next) = (old == 0 || old == key as u64, key as u64);
        let own = &slot.owner;
        if !ok || own.compare_exchange(old, next, AcqRel, Relaxed).is_err() {
            continue;
        }
        let local_ptr = slot.state.0.get().cast::<Local>();
        unsafe { local_ptr.write_bytes(0, 1) };
        unsafe { &*local_ptr }.execution.init();
        guard.store(from_ref(slot).cast_mut(), Release);
        return Some(slot);
    }
    // At live capacity, keep this guard disabled to avoid scanning on every event.
    None
}
#[cfg(all(
    test,
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) fn fill_slots() {
    let guards = [const { AtomicPtr::new(null_mut()) }; THREADS.len()];
    for guard in &guards {
        let Some(slot_ref) = claim(guard) else {
            panic!("early slot exhaustion");
        };
        unsafe {
            (*slot_ref.state.0.get().cast::<Local>())
                .callbacks
                .depth
                .set(1)
        };
    }
    let exhausted = AtomicPtr::new(null_mut());
    assert!(claim(&exhausted).is_none());
    assert_eq!(exhausted.load(Acquire), dangling_mut());
}
/// Borrow the current thread's claimed helper state slot (never shared across threads).
pub fn thread_state() -> Option<&'static ThreadState> {
    Some(&local()?.helpers)
}
impl ThreadState {
    /// Read fields of the active replay sample without escaping a lifetime.
    pub(crate) fn with_sample<R>(&self, read: impl FnOnce(&PerfSample) -> R) -> Option<R> {
        unsafe { self.sample.get().as_ref() }.map(read)
    }
    /// Borrow the active thread-local probe read cache window mutably during a probe call.
    pub(crate) fn with_window_mut<R>(&self, edit: impl FnOnce(&mut ProbeWindow) -> R) -> Option<R> {
        unsafe { self.window.get().as_mut() }.map(edit)
    }
}
/// One snapshot per outer event, shared by nested tail calls without per-slot BSS bloat.
pub(crate) fn with_window<T>(run: impl FnOnce() -> T) -> T {
    let state = some_or_return!(thread_state(), run());
    let mut window = ProbeWindow::default();
    let prev = state.window.replace(&raw mut window);
    let out = run();
    state.window.set(prev);
    out
}
pub fn execution() -> Option<&'static platform::Tls> {
    Some(&local()?.execution)
}
pub(crate) fn scratch_cell() -> Option<&'static Cell<i32>> {
    Some(&local()?.scratch)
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
pub type IterSlot<'a> = (&'a mut [u8], &'a mut usize, [u64; 2]);
/// Bind a stack-local iterator buffer for `run` and pass its token ID.
pub fn with_iter_buf<R>(slot: &mut IterSlot<'_>, run: impl FnOnce(u64) -> R) -> Option<R> {
    let (st, ptr) = (thread_state()?, from_mut(slot).cast());
    let prev = (st.sample.replace(null()), st.iter.replace(ptr));
    let _guard = DropGuard::new(prev, |(old_sample, old_iter)| {
        st.sample.set(old_sample);
        st.iter.set(old_iter);
    });
    Some(run(ptr as u64))
}
/// Borrow the active thread-local iterator buffer exclusively (rejecting reentrant calls).
pub fn with_active_iter<R>(run: impl FnOnce(u64, &mut IterSlot<'_>) -> R) -> Option<R> {
    let (st, busy) = (thread_state()?, without_provenance_mut(1));
    let ptr = (st.iter.get().addr() > 1).then(|| st.iter.replace(busy))?;
    let _guard = DropGuard::new(ptr, |old| st.iter.set(old));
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
    for atom in [&PROCESS.pid, &PROCESS.host_pid] {
        atom.store(0, Relaxed);
    }
    for atom in [&PROCESS.cgroup, &PROCESS.ino, &PROCESS.dev] {
        atom.store(0, Relaxed);
    }
    PROCESS.comm.store(Default::default(), Relaxed);
    PROCESS.fork_gen.fetch_add(1, Relaxed);
    // Do not claim a parent's slot just to discard it.
    let guard = tls_guard();
    let survivor = guard.load(Acquire);
    for slot in &THREADS {
        let old = slot.owner.load(Relaxed);
        if eq(slot, survivor) {
            unsafe { (&raw mut (*slot.state.0.get().cast::<Local>()).helpers).write_bytes(0, 1) };
            #[cfg(target_os = "linux")]
            slot.owner.store(next_owner(old, super::os::tid()), Relaxed);
        } else if old != 0 {
            slot.owner.store(0, Relaxed);
        }
    }
    let _ = guard.compare_exchange(dangling_mut(), Default::default(), Release, Relaxed);
}
