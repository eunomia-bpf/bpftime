// SPDX-License-Identifier: MIT
use super::platform;
use crate::TaskStruct;
use core::{
    cell::UnsafeCell,
    ffi::{c_char, c_void},
    ptr::null_mut,
    sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, Ordering::*},
};
pub const SUPPORTED: bool = cfg!(all(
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

pub const SIZE: usize = 65536;
// Callers also load register words directly at stack + 4096.
pub static ZERO_STACK: [u64; SIZE / 8] = [0; SIZE / 8];

// C layout in attach_callback.h. Pointers are owned by the active callback.
#[repr(C)]
#[derive(Default)]
pub struct Override {
    pub set: Option<unsafe extern "C" fn(*mut core::ffi::c_void, u64, u64)>,
    pub data: *mut core::ffi::c_void,
}
#[repr(C)]
pub struct Callbacks {
    pub override_cb: Override,
    pub ip: usize,
    pub depth: u32,
    pub suppressed: bool,
    pub generation: u64,
    pub signal: *mut core::ffi::c_void,
    pub signal_depth: u32,
    pub cpu_context: *const u64,
    pub next_callback: *mut core::ffi::c_void,
}

pub(crate) struct Process {
    pub pid: AtomicI32,
    pub host_pid: AtomicU32,
    pub comm: AtomicPtr<c_char>,
    #[cfg(any(test, target_os = "linux"))]
    pub path: UnsafeCell<[c_char; 4097]>,
    pub cgroup: AtomicU64,
    pub dev: AtomicU64,
    pub ino: AtomicU64,
    pub fork_gen: AtomicU32,
    pub fork_ready: AtomicBool,
}
// Only the winner of the comm claim writes path, before publishing the basename.
unsafe impl Sync for Process {}
pub(crate) static PROCESS: Process = unsafe { core::mem::zeroed() };
impl Process {
    // Credentials may change even between events on the same thread.
    pub fn uid_gid(&self) -> u64 {
        unsafe extern "C" {
            safe fn getuid() -> u32;
            safe fn getgid() -> u32;
        }
        (u64::from(getgid()) << 32) | u64::from(getuid())
    }
}
record!(PerfSample {
    pid: i32, tid: i32, fsbase: u64, stack_rsp: usize, stack_data: *const u8, stack_len: usize, comm: *const c_char, ktime_ns: u64,
    has_cookie: bool, attach_cookie: u64, func_ip: u64,
}, Default);
#[cfg(target_os = "linux")]
record!(StackBounds {
    lo: usize,
    hi: usize
});
record!(ProbeWindow {
    base: usize,
    len: usize,
    prev: usize,
    storage: [u8; 512]
});
pub struct ThreadState {
    pub task: TaskStruct,
    pub sample: *const PerfSample,
    pub caller: u32,
    pub depth: u32,
    pub cache: *mut *const u8,
    pub(crate) tid: u32,
    #[cfg(any(test, target_os = "linux"))]
    pub(crate) host_tid: u32,
    pub(crate) random: u64,
    pub(crate) pushing: bool,
    pub(crate) window: *mut ProbeWindow,
    #[cfg(target_os = "linux")]
    pub(crate) stack: StackBounds,
    pub(crate) iter: *mut u8,
}
struct Local {
    helpers: UnsafeCell<ThreadState>,
    scratch: UnsafeCell<i32>,
    execution: platform::Tls,
    callbacks: UnsafeCell<Callbacks>,
    leases: AtomicPtr<c_void>,
    fork_locked: core::cell::Cell<bool>,
}
pub(crate) struct ThreadSlot {
    owner: AtomicU64,
    state: UnsafeCell<Local>,
}
// Only the winning thread may access state until it exits. Zero is unowned.
unsafe impl Sync for ThreadSlot {}
pub(crate) static THREADS: [ThreadSlot; 16384] = [const { unsafe { core::mem::zeroed() } }; 16384];

// A fresh TLS guard distinguishes a recycled thread pointer from a nested
// callback. A signal interrupting the initial claim must skip tracing.
#[cfg(target_os = "linux")]
core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    ".balign 8",
    ".hidden bpftime_guard",
    ".global bpftime_guard",
    ".type bpftime_guard,%tls_object",
    ".size bpftime_guard,8",
    "bpftime_guard:",
    ".zero 8",
    ".popsection"
);
#[cfg(target_os = "macos")]
core::arch::global_asm!(
    ".tbss _bpftime_guard_data, 8, 3",
    ".section __DATA,__thread_vars,thread_local_variables",
    ".p2align 3",
    ".private_extern _bpftime_guard",
    "_bpftime_guard:",
    ".quad __tlv_bootstrap, 0, _bpftime_guard_data",
    ".text"
);
#[inline]
fn local() -> Option<&'static Local> {
    // Only this thread and its signal handlers see the aligned TLS word.
    let guard = unsafe { &*crate::tls!("bpftime_guard", AtomicPtr<Local>) };
    let mut p = guard.load(Acquire);
    if p.is_null() {
        p = claim(guard);
    }
    // Only a claimed slot can be dereferenced, including after a lost claim.
    return_if!(p == core::ptr::dangling_mut(), None);
    unsafe { p.as_ref() }
}
#[cfg(target_os = "linux")]
fn next_owner(old: u64, tid: u32) -> u64 {
    ((old >> 32) + 1) << 32 | u64::from(tid)
}

// The guard is private to this thread and can only contain a slot it owns,
// null, or the in-progress/disabled sentinel.
#[cold]
fn claim(guard: &AtomicPtr<Local>) -> *mut Local {
    if let Err(p) = guard.compare_exchange(null_mut(), core::ptr::dangling_mut(), Acquire, Acquire)
    {
        return p;
    }
    let key = core::ptr::from_ref(guard) as usize;
    #[cfg(target_os = "linux")]
    let tid = match super::os::tid() as i32 {
        t @ 1.. => t as u32,
        _ => return null_mut(),
    };
    let first = ((key >> 12) ^ (key >> 3)) % THREADS.len();
    for slot in THREADS.iter().cycle().skip(first).take(THREADS.len()) {
        let tag = &slot.owner;
        let old = tag.load(Acquire);
        #[cfg(target_os = "linux")]
        let next = {
            if old != 0 {
                // Only ESRCH proves death. Compare the generation too in case
                // another claimant recycled this TID during tgkill.
                let nr = if super::os::X86 { 234 } else { 131 };
                let args = [crate::local_pid() as usize, old as u32 as usize, 0, 0, 0, 0];
                if old as u32 == tid || unsafe { super::raw(nr, args) } != -3 {
                    continue;
                }
            }
            next_owner(old, tid)
        };
        #[cfg(target_os = "macos")]
        let next = match old {
            0 => key as u64,
            _ if old == key as u64 => old,
            _ => continue,
        };
        if tag.compare_exchange(old, next, AcqRel, Relaxed).is_err() {
            continue;
        }
        let p = slot.state.get();
        unsafe {
            p.write_bytes(0, 1);
            (*p).execution.init();
            #[cfg(target_os = "linux")]
            {
                (*(*p).helpers.get()).tid = tid;
            }
        }
        guard.store(p, Release);
        return p;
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
        let p = claim(guard);
        assert!(!p.is_null(), "early slot exhaustion");
        unsafe { (*(*p).callbacks.get()).depth = 1 };
    }
    let exhausted = AtomicPtr::new(null_mut());
    assert!(claim(&exhausted).is_null());
    assert_eq!(exhausted.load(Acquire), core::ptr::dangling_mut());
}
pub fn tls() -> *mut ThreadState {
    local().map_or(null_mut(), |t| t.helpers.get())
}
pub fn current() -> u64 {
    return_if!(!SUPPORTED, 0);
    // The active callback owns both the task bytes and the optional sample.
    unsafe {
        // External CO-RE offsets may extend beyond the compact task.
        return_if!((*crate::config_ptr()).external_btf, 0);
        let t = tls();
        return_if!(t.is_null(), 0);
        let p = &raw mut (*t).task;
        let id = crate::identity();
        let base = (*t).sample.as_ref().map_or_else(tp, |s| s.fsbase);
        (*p).pid = id as u32;
        (*p).tgid = (id >> 32) as u32;
        (*p).thread.fsbase = base;
        (*p).thread.uw.tp_value = base;
        (*p).stack = ZERO_STACK.as_ptr() as usize;
        (*p).group_leader = p as usize;
        crate::comm((&raw mut (*p).comm).cast(), 16);
        p as u64
    }
}
pub fn execution() -> Option<&'static platform::Tls> {
    Some(&local()?.execution)
}
pub(crate) fn fork_locked() -> Option<&'static core::cell::Cell<bool>> {
    Some(&local()?.fork_locked)
}
pub(crate) fn leases() -> Option<&'static AtomicPtr<c_void>> {
    Some(&local()?.leases)
}
pub(crate) fn scratch() -> *mut i32 {
    local().map_or(null_mut(), |t| t.scratch.get())
}
pub(crate) fn active() -> bool {
    local().is_some_and(|t| unsafe { (*t.callbacks.get()).depth != 0 })
}
pub fn bpftime_callback_state() -> *mut Callbacks {
    local().map_or(null_mut(), |t| t.callbacks.get())
}
/// The outermost callback resets depth when it returns.
#[inline]
pub fn enter_callback() -> Option<*mut Callbacks> {
    unsafe {
        return_if!(
            bpftime_attach_common::process_attach_callbacks_suppressed.load(Acquire),
            None
        );
        let state = local()?.callbacks.get();
        return_if!((*state).suppressed || (*state).depth != 0, None);
        (*state).depth = 1;
        (*state).generation = (*state).generation.wrapping_add(1);
        Some(state)
    }
}
/// Return the previous suppression flag for restoration after loading.
pub fn suppress_callbacks(value: bool) -> bool {
    local().is_none_or(|t| unsafe { (&raw mut (*t.callbacks.get()).suppressed).replace(value) })
}
// Only the native fixture calls bpftime_enter_callback().
#[cfg(all(test, map_fixtures))]
#[export_name = "bpftime_callback_state"]
extern "C" fn fixture_state() -> *mut Callbacks {
    bpftime_callback_state()
}
// Called only by the child fork handler.
pub(crate) unsafe fn reset_identity() {
    // The survivor keeps its active callback, execution scope and pinned frames.
    PROCESS.pid.store(0, Relaxed);
    PROCESS.host_pid.store(0, Relaxed);
    PROCESS.comm.store(null_mut(), Relaxed);
    PROCESS.cgroup.store(0, Relaxed);
    PROCESS.ino.store(0, Relaxed);
    PROCESS.dev.store(0, Relaxed);
    PROCESS.fork_gen.fetch_add(1, Relaxed);
    // Do not claim a parent's slot just to discard it.
    let guard = unsafe { &*crate::tls!("bpftime_guard", AtomicPtr<Local>) };
    let survivor = guard.load(Acquire);
    for slot in &THREADS {
        let old = slot.owner.load(Relaxed);
        if slot.state.get() == survivor {
            unsafe { (*slot.state.get()).helpers.get().write_bytes(0, 1) };
            #[cfg(target_os = "linux")]
            slot.owner.store(next_owner(old, super::os::tid()), Relaxed);
        } else if old != 0 {
            slot.owner.store(0, Relaxed);
        }
    }
    let _ = guard.compare_exchange(core::ptr::dangling_mut(), null_mut(), Release, Relaxed);
}
