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

// The native fixture shares the prefix through generation in attach_callback.h.
// Pointers are owned by the active callback.
#[repr(C)]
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
    pub signal_depth: AtomicU32,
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
// Odd values are never readable. A tagged slot retains its provenance so
// child reset can preserve the reservation before initialization completes.
const _: () = assert!(align_of::<Local>() >= 2);
const IN_PROGRESS: *mut Local = core::ptr::without_provenance_mut(1);
const EXHAUSTED: *mut Local = core::ptr::without_provenance_mut(3);
// Child reset cancels an unpinned claim, but must leave an outer reset alone.
const CLAIMING: *mut Local = core::ptr::without_provenance_mut(5);

#[inline]
fn local() -> Option<&'static Local> {
    // Only this thread and its signal handlers see the aligned TLS word.
    let guard = unsafe { &*crate::tls!("bpftime_guard", AtomicPtr<Local>) };
    let mut p = guard.load(Acquire);
    if p.is_null() {
        p = claim(guard);
    }
    // Only a claimed slot can be dereferenced, including after a lost claim.
    return_if!(p.addr() & 1 != 0, None);
    unsafe { p.as_ref() }
}
#[cfg(target_os = "linux")]
fn next_owner(old: u64, tid: u32) -> u64 {
    ((old >> 32) + 1) << 32 | u64::from(tid)
}

#[cold]
fn claim(guard: &AtomicPtr<Local>) -> *mut Local {
    loop {
        if let Err(p) = guard.compare_exchange(null_mut(), CLAIMING, AcqRel, Acquire) {
            return p;
        }
        let p = reserve(guard).map_or(EXHAUSTED, |s| s.state.get());
        // Pin before the first write. Reset may already have released this
        // reservation and another child thread may own it. Never undo its CAS.
        if let Err(current) = pin(guard, p) {
            if current.is_null() {
                continue;
            }
            return current;
        }
        return_if!(p == EXHAUSTED, p);
        // Leave the helper TID zero until first use, even if fork interrupts publication.
        unsafe {
            p.write_bytes(0, 1);
            (*p).execution.init();
        }
        guard.store(p, Release);
        return p;
    }
}

fn pin(guard: &AtomicPtr<Local>, p: *mut Local) -> Result<*mut Local, *mut Local> {
    // EXHAUSTED is already odd and stays cached until the next child reset.
    guard.compare_exchange(CLAIMING, p.map_addr(|a| a | 1), AcqRel, Acquire)
}

fn reserve(guard: &AtomicPtr<Local>) -> Option<&'static ThreadSlot> {
    let key = core::ptr::from_ref(guard) as usize;
    #[cfg(target_os = "linux")]
    let tid = match super::helpers::tid() as i32 {
        t @ 1.. => t as u32,
        _ => return None,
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
                let nr = if super::helpers::X86 { 234 } else { 131 };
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
        return Some(slot);
    }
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
        let p = claim(guard);
        assert_ne!(p, EXHAUSTED, "early slot exhaustion");
        unsafe { (*(*p).callbacks.get()).depth = 1 };
    }
    let exhausted = AtomicPtr::new(null_mut());
    assert_eq!(claim(&exhausted), EXHAUSTED);
    assert_eq!(exhausted.load(Acquire), EXHAUSTED);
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
// Only the native fixture calls bpftime_enter_callback().
#[cfg(all(test, map_fixtures))]
#[export_name = "bpftime_callback_state"]
extern "C" fn fixture_state() -> *mut Callbacks {
    bpftime_callback_state()
}
fn begin_reset(guard: &AtomicPtr<Local>) -> (*mut Local, bool) {
    // Only the reset that takes ownership may reopen the guard after the scan.
    match guard.try_update(AcqRel, Acquire, |p| {
        (p.is_null() || p == CLAIMING || p == EXHAUSTED).then_some(IN_PROGRESS)
    }) {
        Ok(_) => (null_mut(), true),
        Err(p) => (p, false),
    }
}

// Called only by the child fork handler.
pub(crate) unsafe fn reset_identity() {
    let guard = unsafe { &*crate::tls!("bpftime_guard", AtomicPtr<Local>) };
    let (raw, acquired) = begin_reset(guard);
    // The survivor keeps its active callback, execution scope and pinned frames.
    PROCESS.pid.store(0, Relaxed);
    PROCESS.host_pid.store(0, Relaxed);
    PROCESS.comm.store(null_mut(), Relaxed);
    PROCESS.cgroup.store(0, Relaxed);
    PROCESS.ino.store(0, Relaxed);
    PROCESS.dev.store(0, Relaxed);
    PROCESS.fork_gen.fetch_add(1, AcqRel);
    unsafe { reset_slots(&THREADS, raw) };
    if acquired {
        guard.store(null_mut(), Release);
    }
}

// Called with the surviving thread's guard held for the entire scan.
unsafe fn reset_slots(slots: &[ThreadSlot], raw: *mut Local) {
    // Untag the pinned slot. IN_PROGRESS (a nested reset) maps to null.
    let survivor = raw.map_addr(|a| a & !1);
    for slot in slots {
        let old = slot.owner.load(Relaxed);
        if slot.state.get() == survivor {
            // A tagged survivor may be partway through zeroing Local.
            if raw == survivor {
                unsafe { (*survivor).helpers.get().write_bytes(0, 1) };
            }
            #[cfg(target_os = "linux")]
            let _ = slot.owner.compare_exchange(
                old,
                next_owner(old, super::helpers::tid()),
                Relaxed,
                Relaxed,
            );
        } else if old != 0 {
            let _ = slot.owner.compare_exchange(old, 0, Relaxed, Relaxed);
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::{attach::owner::tests::child, sys::helpers::tid};

    fn isolated(run: impl FnOnce(&AtomicPtr<Local>)) {
        unsafe {
            child(|| {
                reset_identity();
                run(&*crate::tls!("bpftime_guard", AtomicPtr<Local>));
                true
            });
        }
    }

    fn candidate(guard: &AtomicPtr<Local>) -> &'static ThreadSlot {
        reserve(guard).unwrap_or_else(|| panic!("no free thread slot"))
    }

    fixture!(isolated, reset_interrupts_unpublished_claim, |guard| {
        guard.store(CLAIMING, Release);
        let first = candidate(guard);
        let pending = candidate(guard);
        let p = pending.state.get();
        unsafe {
            (*(*p).callbacks.get()).depth = 7;
            child(|| {
                reset_identity();
                assert_eq!(pin(guard, p), Err(null_mut()));
                assert_eq!(pending.owner.load(Acquire), 0);
                assert_eq!((*(*p).callbacks.get()).depth, 7);

                // The child's lease lookup can win the retry before claim resumes.
                let lease = leases().unwrap_or_else(|| panic!("missing child slot"));
                assert_eq!(pin(guard, p), Err(first.state.get()));
                let current = &*first.state.get();
                assert_eq!(bpftime_callback_state(), current.callbacks.get());
                core::ptr::eq(lease, &current.leases) && first.owner.load(Acquire) as u32 == tid()
            });
        }
    });

    fn pinned(guard: &AtomicPtr<Local>) -> &'static ThreadSlot {
        guard.store(CLAIMING, Release);
        let slot = candidate(guard);
        assert!(pin(guard, slot.state.get()).is_ok());
        slot
    }

    fixture!(isolated, reset_preserves_initializing_slot, |guard| {
        let slot = pinned(guard);
        let p = slot.state.get();
        // Pause the zero-fill immediately before the cached TID.
        let split = core::mem::offset_of!(Local, helpers) + core::mem::offset_of!(ThreadState, tid);
        let parent = tid();
        unsafe {
            (*(*p).helpers.get()).tid = parent;
            p.cast::<u8>().write_bytes(0, split);
            child(|| {
                reset_identity();
                assert_eq!((*(*p).helpers.get()).tid, parent);
                assert_eq!(slot.owner.load(Acquire) as u32, tid());
                assert_eq!(guard.load(Acquire), p.map_addr(|a| a | 1));
                assert!(bpftime_callback_state().is_null() && leases().is_none());
                p.cast::<u8>()
                    .add(split)
                    .write_bytes(0, size_of::<Local>() - split);
                (*p).execution.init();
                guard.store(p, Release);
                (*tls()).tid == 0 && tid() != parent
            });
        }
        // Repeat reset here so a live sibling can probe the same candidate.
        unsafe { reset_identity() };
        crate::tests::parallel(1, |_| {
            assert!(!core::ptr::eq(candidate(guard), slot));
        });
    });

    fixture!(isolated, reset_just_before_publication, |guard| {
        let p = pinned(guard).state.get();
        PROCESS.fork_ready.store(true, Release);
        unsafe {
            p.write_bytes(0, 1);
            (*p).execution.init();
            child(|| {
                reset_identity();
                guard.store(p, Release);
                assert_eq!((*tls()).tid, 0);
                crate::identity() as u32 == tid() && (*tls()).tid == tid()
            });
        }
    });

    fixture!(isolated, reset_nested_keeps_guard, |guard| {
        assert!(guard.load(Acquire).is_null());
        let (raw, acquired) = begin_reset(guard);
        assert!(acquired);
        let (head, tail) = THREADS.split_at(THREADS.len() / 2);
        unsafe { reset_slots(head, raw) };
        unsafe { reset_identity() };
        assert_eq!(guard.load(Acquire), IN_PROGRESS);
        assert!(bpftime_callback_state().is_null() && leases().is_none());
        unsafe { reset_slots(tail, raw) };
        guard.store(null_mut(), Release);
        assert!(!bpftime_callback_state().is_null());
        assert_eq!(unsafe { (*tls()).tid }, 0);
    });
}
