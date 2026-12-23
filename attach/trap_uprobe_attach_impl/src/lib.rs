// SPDX-License-Identifier: MIT
#![no_std]
use bpftime_attach_base::{register_helpers, release};
use bpftime_runtime::{return_if, Ops, Register, Run};

use bpftime_attach_common::linux::{MappedRegion, OwnedFd};
use core::ffi::c_void;
use core::ptr::{from_ref, null, null_mut};
use core::sync::atomic::{Ordering::*, *};
use patch::{Code, Instruction};
use state::Writer;

#[cfg_attr(target_arch = "riscv64", path = "riscv64.rs")]
#[cfg_attr(target_arch = "x86_64", path = "x86_64.rs")]
#[cfg_attr(target_arch = "aarch64", path = "aarch64.rs")]
mod arch;
mod os;
mod patch;
mod signal;
mod state;

extern crate bpftime_runtime;

const ENTRY: i32 = 6;
const RETURN: i32 = 7;
const OVERRIDE: i32 = 1008;
const REPLACE: i32 = 1009;
static SPLITS: AtomicU64 = AtomicU64::new(0);
static EXHAUSTED: AtomicU64 = AtomicU64::new(0);
static FAILURES: AtomicU64 = AtomicU64::new(0);

#[no_mangle]
#[allow(unsafe_code)]
extern "C" fn bpftime_trap_count(which: i32) -> u64 {
    match which {
        0 => &SPLITS,
        1 => &EXHAUSTED,
        _ => &FAILURES,
    }
    .load(Relaxed)
}

static NEXT: AtomicUsize = AtomicUsize::new(0);
static END: AtomicUsize = AtomicUsize::new(0);

#[allow(unsafe_code)]
impl Writer {
    // Bump storage for permanent nodes, serialized by the writer guard.
    fn retain<T: 'static>(&mut self, value: T) -> Result<&'static T, i32> {
        let layout = core::alloc::Layout::new::<T>();
        let mut end = END.load(Acquire);
        let next = NEXT.load(Acquire);
        let mut addr = next.checked_next_multiple_of(layout.align()).unwrap_or(0);
        if addr == 0 || addr > end || layout.size() > end - addr {
            // Invalidate the old limit first. Mappings need not grow upwards,
            // so even a new cursor below the old limit must never use that limit.
            END.store(0, Release);
            NEXT.store(0, Release);
            let size = layout.size().max(65536);
            let arena = MappedRegion::writable(size)?;
            return_if!(!arena.as_ptr().cast::<T>().is_aligned(), Err(-os::ENOMEM));
            addr = arena.leak();
            end = addr + size;
        }
        NEXT.store(addr + layout.size(), Release);
        END.store(end, Release);
        // The cursor reserves aligned, disjoint storage before publication.
        let slot = addr as *mut core::mem::MaybeUninit<T>;
        Ok(unsafe { (*slot).write(value) })
    }
}

// Published nodes live for the process lifetime, including after unlink:
// another thread may already be in a slot or about to enter a callback.
struct Entry {
    owner: usize,
    id: i32,
    kind: i32,
    callback: Call,
    enabled: AtomicBool,
    // Low 32 bits count readers. The high bits distinguish child resets.
    active: AtomicU64,
    next: AtomicPtr<Entry>,
}

struct Site {
    code: Code,
    first: AtomicPtr<Entry>,
    older: Option<&'static Site>,
}
static SITES: AtomicPtr<Site> = AtomicPtr::new(null_mut());

#[allow(unsafe_code)]
fn sites() -> impl Iterator<Item = &'static Site> {
    // Both lists publish permanent nodes with release stores.
    core::iter::successors(unsafe { SITES.load(Acquire).as_ref() }, |s| s.older)
}
fn find_site(addr: usize) -> Option<&'static Site> {
    sites().find(|s| s.code.addr == addr)
}
#[allow(unsafe_code)]
fn entries(site: &Site) -> impl Iterator<Item = &'static Entry> {
    unsafe {
        core::iter::successors(site.first.load(Acquire).as_ref(), |e| {
            e.next.load(Acquire).as_ref()
        })
    }
}

#[allow(unsafe_code)]
unsafe fn site_for(writer: &mut Writer, addr: usize) -> Result<&'static Site, i32> {
    let previous = find_site(addr);
    if let Some(site) = previous {
        site.code.repair()?;
        return_if!(site.code.armed.load(Relaxed), Ok(site));
    }
    let (insn, prot) = unsafe { patch::decode(addr) }?;
    if let Some(site) = previous.filter(|s| s.code.insn == insn) {
        return Ok(site);
    }
    let site = writer.retain(Site {
        code: Code::new(addr, insn, prot)?,
        first: AtomicPtr::new(null_mut()),
        older: sites().next(),
    })?;
    SITES.store(from_ref(site).cast_mut(), Release);
    Ok(site)
}

/// # Safety
/// Supply a live site and a readable Call prefix. Its data must remain
/// live until detach or retirement drains all invocations.
#[no_mangle]
#[allow(unsafe_code)]
pub unsafe extern "C" fn bpftime_trap_attach(
    owner: usize,
    id: i32,
    addr: usize,
    kind: i32,
    callback: Ptr,
) -> i32 {
    return_if!(callback.is_null(), -os::EINVAL);
    unsafe { attach(owner, id, addr, kind, callback.cast::<Call>().read()) }
}

type Ptr = *mut c_void;
#[cfg(test)]
type Str = *const core::ffi::c_char;
#[cfg(test)]
#[path = "../tests/unit/api_test.rs"]
mod api;
#[cfg(trap_fixture)]
#[path = "../tests/common/audit.rs"]
mod audit;

#[cfg(any(test, trap_fixture))]
#[cfg_attr(trap_fixture, no_mangle)]
#[allow(unsafe_code)]
extern "C" fn set_result(value: u64) -> u64 {
    unsafe {
        use bpftime_runtime::{bpftime_callback_state, some_or_return, Override};
        let state = some_or_return!(bpftime_callback_state().as_ref(), -os::EINVAL as u64);
        let Override { set: Some(f), data } = state.override_cb else {
            return -os::EINVAL as u64;
        };
        f(data, 0, value);
    }
    0
}

/// # Safety
/// Register once with a live, exclusive attachment context.
#[export_name = "bpftime_trap_uprobe_register"]
#[allow(unsafe_code)]
pub unsafe extern "C" fn register(ctx: Ptr) -> i32 {
    use bpftime_attach_common::uprobe::bpftime_uprobe_parse;
    unsafe {
        Ops {
            attach: Some(bpftime_trap_arm),
            detach: Some(bpftime_trap_remove),
            parse: Some(bpftime_uprobe_parse),
            free: Some(release),
            mapped: None,
            destroy: Some(bpftime_trap_destroy),
            signal: true,
            helpers: Some(signal::helpers),
            stack: None,
        }
        .register(ctx, &[ENTRY, RETURN, OVERRIDE, REPLACE], ctx)
    }
}
#[repr(C)]
struct Call(Run, Ptr, usize);

#[cfg_attr(trap_fixture, no_mangle)]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_trap_arm(owner: Ptr, run: Run, data: Ptr, addr: Ptr, ty: i32) -> i32 {
    static NEXT: AtomicI32 = AtomicI32::new(1);
    let id = NEXT.fetch_add(1, Relaxed);
    return_if!(id <= 0, -os::ENOMEM);
    return_if!(data.is_null(), -os::EINVAL);
    let call = Call(run, data, size_of::<arch::Regs>());
    unsafe { attach(owner as usize, id, addr as usize, ty, call) }
}
#[cfg_attr(trap_fixture, no_mangle)]
#[allow(unsafe_code)]
extern "C" fn bpftime_trap_remove(p: Ptr, id: i32) -> i32 {
    let owner = p as usize;
    for s in sites().filter(|s| s.targets(owner, id).next().is_some()) {
        let addr = s.code.addr;
        let mut removed = false;
        let rc = unsafe { bpftime_trap_detach(owner, addr, id, &mut removed) };
        return_if!(id != 0, rc);
        if !removed {
            bpftime_trap_retire(owner, addr, null())
        }
    }
    -os::ENOENT
}
extern "C" fn bpftime_trap_destroy(p: Ptr) {
    bpftime_trap_remove(p, 0);
}
// Register before the first writer can publish a probe. The child must reset
// before it can start new readers, including when the backend is used directly.
#[allow(unsafe_code)]
fn ensure_fork_reset() -> Result<(), i32> {
    extern "C" {
        fn pthread_once(once: *mut i32, init: extern "C" fn()) -> i32;
        fn pthread_atfork(prepare: usize, parent: usize, child: extern "C" fn()) -> i32;
    }
    static mut ONCE: i32 = 0;
    static ERROR: AtomicI32 = AtomicI32::new(0);
    extern "C" fn register() {
        ERROR.store(unsafe { pthread_atfork(0, 0, state::after_fork) }, Relaxed);
    }
    unsafe { pthread_once(&raw mut ONCE, register) };
    let err = ERROR.load(Relaxed);
    (err == 0).then_some(()).ok_or(-err)
}

#[allow(unsafe_code)]
unsafe fn attach(owner: usize, id: i32, addr: usize, kind: i32, callback: Call) -> i32 {
    return_if!(
        addr == 0 || !matches!(kind, ENTRY | RETURN | OVERRIDE | REPLACE),
        -os::EINVAL
    );
    let install = || {
        ensure_fork_reset()?;
        let mut writer = Writer::try_lock().ok_or(-os::EBUSY)?;
        signal::install(&mut writer)?;
        let site = unsafe { site_for(&mut writer, addr) }?;
        let tail = site.tail(kind)?;
        let entry = writer.retain(Entry {
            owner,
            id,
            kind,
            callback,
            enabled: AtomicBool::new(false),
            active: AtomicU64::new(0),
            next: AtomicPtr::new(null_mut()),
        })?;
        tail.store(from_ref(entry).cast_mut(), Release);
        let code = &site.code;
        if let Err(err) = unsafe { code.write(true) } {
            // If rollback is denied, keep a callback-free executable site.
            if code.armed.load(Relaxed) {
                let _ = unsafe { code.write(false) };
            }
            tail.store(null_mut(), Release);
            return Err(err);
        }
        entry.enabled.store(true, SeqCst);
        Ok(())
    };
    install().err().unwrap_or(id)
}

// A reader can hold the callback before the runtime counts it in Link.active.
// Drain outside the writer lock before destroy lets the runtime unmap the link.
#[no_mangle]
#[allow(unsafe_code)]
extern "C" fn bpftime_trap_retire(owner: usize, addr: usize, self_cb: *const c_void) {
    for e in sites()
        .filter(|s| s.code.addr == addr)
        .flat_map(|s| s.targets(owner, 0))
    {
        e.disable();
        // The invoking callback cannot leave until its destructor returns.
        let floor = u32::from(!self_cb.is_null() && core::ptr::eq(e.callback.1, self_cb));
        while e.readers() > floor {
            os::yield_now();
        }
    }
}

// The contention checks deliberately hold the process-wide writer.
#[cfg(test)]
extern crate std;
#[cfg(test)]
#[path = "../tests/unit/probes_test.rs"]
mod probes;
#[cfg(test)]
static REGISTRY: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn busy_detach_keeps_probe_active() {
    let _registry = REGISTRY.lock().unwrap();
    use probes::{add_one, arm, count, detach, HITS};
    let addr = add_one as *const () as usize;
    HITS.store(0, Relaxed);
    arm(addr, ENTRY, count);
    let s = find_site(addr).unwrap();
    let entry = entries(s).next().unwrap();
    // Keep one invocation in flight until the detach exhausts its wait budget.
    entry.active.fetch_add(1, SeqCst);
    let result = probes::try_detach(addr, addr, ENTRY);
    entry.active.fetch_sub(1, SeqCst);
    assert_eq!(result, (-os::EBUSY, false));
    assert!(entry.enabled.load(SeqCst));
    assert!(s.code.armed.load(SeqCst));
    assert_eq!(add_one(7), 8);
    detach(addr, ENTRY);
    assert_eq!(HITS.load(Relaxed), 1);
}

#[no_mangle]
/// # Safety
/// Use a live probe site and valid callback or result storage for this owner.
#[allow(unsafe_code)]
pub unsafe extern "C" fn bpftime_trap_detach(
    owner: usize,
    addr: usize,
    id: i32,
    removed: &mut bool,
) -> i32 {
    let mut detach = || {
        let mut guard = Writer::try_lock().ok_or(-os::EBUSY)?;
        let s = find_site(addr).ok_or(-os::ENOENT)?;
        let mut targets = s.targets(owner, id).peekable();
        let first = *targets.peek().ok_or(-os::ENOENT)?;
        let was_enabled = first.enabled.load(Relaxed);
        targets.for_each(Entry::disable);
        let active = entries(s).any(|e| e.enabled.load(Relaxed));
        let result = if active {
            Ok(())
        } else {
            unsafe { s.code.write(false) }
        };
        // Keep a failed single-id detach retryable while the probe is armed.
        if result.is_err() && id != 0 && s.code.armed.load(Relaxed) {
            first.enabled.store(was_enabled, SeqCst);
            return result;
        }

        // Bound stack space and share one wait budget across all batches.
        let mut pending = [first; 32];
        let mut yields = 1_000_000;
        loop {
            let disabled = s.targets(owner, id).filter(|e| !e.enabled.load(Relaxed));
            let mut count = 0;
            for (slot, e) in pending.iter_mut().zip(disabled) {
                *slot = e;
                count += 1;
            }
            let batch = &pending[..count];
            // A callback may itself need the writer lock.
            drop(guard);
            let drained = batch.iter().all(|e| e.quiesce(&mut yields));
            return_if!(!drained && (id == 0 || !was_enabled), Err(-os::EBUSY));
            // On contention the disabled nodes stay linked for a later retry.
            guard = Writer::try_lock().ok_or(-os::EBUSY)?;
            if !drained {
                // Another detach may have unlinked this entry while we waited.
                if entries(s).any(|entry| core::ptr::eq(entry, first)) {
                    let result = unsafe { s.code.write(true) };
                    first.enabled.store(s.code.armed.load(Relaxed), SeqCst);
                    result?;
                }
                return Err(-os::EBUSY);
            }
            s.unlink(batch);
            if count < pending.len() {
                break;
            }
        }
        *removed = true;
        result
    };
    detach().err().unwrap_or(0)
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    static IN_CALLBACK: AtomicBool = AtomicBool::new(false);
    static HITS: AtomicUsize = AtomicUsize::new(0);
    extern "C" {
        pub(super) fn fork() -> i32;
        fn alarm(seconds: u32) -> u32;
        fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
        pub(super) fn _exit(status: i32) -> !;
    }

    pub(super) fn wait_for_child(pid: i32) {
        assert!(pid > 0);
        let mut status = 0;
        assert_eq!(unsafe { waitpid(pid, &mut status, 0) }, pid);
        assert_eq!(status, 0);
    }

    fn wait_for_detach(_: &arch::Regs) -> i32 {
        IN_CALLBACK.store(true, SeqCst);
        // Stay in the handler until detach has disabled both callbacks.
        for _ in 0..1_000_000 {
            if sites()
                .filter(|s| s.code.addr == add_two as *const () as usize)
                .flat_map(entries)
                .filter(|e| e.owner == 2)
                .all(|e| !e.enabled.load(SeqCst))
            {
                break;
            }
            os::yield_now();
        }
        for _ in 0..64 {
            os::yield_now();
        }
        IN_CALLBACK.store(false, SeqCst);
        0
    }

    fn entered(regs: &arch::Regs) -> i32 {
        if arch::arg(regs, 0) == Some(41) && add_one(1) == 2 {
            HITS.fetch_add(1, Relaxed);
        }
        0
    }

    fn returned(regs: &arch::Regs) -> i32 {
        if arch::retval(regs) == 42 {
            HITS.fetch_add(1, Relaxed);
        }
        0
    }

    #[unsafe(naked)]
    extern "C" fn add_one(_: u64) -> u64 {
        #[cfg(target_arch = "x86_64")]
        core::arch::naked_asm!("mov rax, rdi", "inc rax", "ret");
        #[cfg(target_arch = "riscv64")]
        core::arch::naked_asm!(
            ".option push; .option rvc; .balign 4; c.nop",
            ".option norvc; addi a0,a0,1; ret; .option pop"
        );
        #[cfg(target_arch = "aarch64")]
        core::arch::naked_asm!("add x0,x0,1", "ret");
    }

    #[inline(never)]
    extern "C" fn add_two(x: u64) -> u64 {
        probes::common::probe_point();
        x + 2
    }

    #[test]
    fn retire_after_fork_discards_inherited_readers_and_writer() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = add_two as *const () as usize;
        assert_eq!(probes::try_attach(1, 1, addr, ENTRY, entered), 1);
        let site = find_site(addr).unwrap();
        let entry = entries(site).next().unwrap();
        entry.active.store(1, SeqCst);
        let writer = Writer::try_lock().unwrap();
        std::thread::spawn(move || unsafe {
            let pid = fork();
            if pid == 0 {
                alarm(2);
                bpftime_trap_retire(1, addr, null());
                _exit(i32::from(Writer::try_lock().is_none()));
            }
            wait_for_child(pid);
        })
        .join()
        .unwrap();
        assert!(entry.enabled.load(SeqCst));
        assert_eq!(entry.active.swap(0, SeqCst), 1);
        assert!(Writer::try_lock().is_none());
        drop(writer);
        assert_eq!(probes::try_detach(1, addr, 1), (0, true));
    }

    #[test]
    fn fork_preserves_only_calling_thread_frames_until_unwind() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = add_two as *const () as usize;
        static FORK_PID: AtomicI32 = AtomicI32::new(-1);
        unsafe {
            let id = probes::try_attach(1, 1, addr, ENTRY, |_| {
                let entry = entries(find_site(add_two as *const () as usize).unwrap())
                    .next()
                    .unwrap();
                // Exercise repeated frames as well as the real dispatch frame.
                let stack = signal::current().unwrap();
                assert!(stack.enter(entry));
                let pid = fork();
                if pid == 0 {
                    alarm(2);
                    if entry.readers() != 2 {
                        _exit(1);
                    }
                }
                stack.leave(entry);
                FORK_PID.store(pid, Relaxed);
                0
            });
            assert_eq!(id, 1);
            let entry = entries(find_site(addr).unwrap()).next().unwrap();
            entry.active.store(1, SeqCst); // A reader on another thread.
            let result = add_two(40);
            let pid = FORK_PID.load(Relaxed);
            if pid == 0 {
                bpftime_trap_retire(1, addr, null());
                _exit(i32::from(result != 42 || entry.readers() != 0));
            }
            wait_for_child(pid);
            assert_eq!(entry.active.swap(0, SeqCst), 1);
            assert_eq!(bpftime_trap_detach(1, addr, 1, &mut false), 0);
        }
    }

    #[test]
    fn retain_recovers_from_missing_arena_cursor() {
        let _registry = REGISTRY.lock().unwrap();
        let mut writer = Writer::try_lock().unwrap();
        NEXT.store(0, Release);
        END.store(65536, Release);
        let value = writer.retain(42_u64).unwrap();
        assert_eq!(*value, 42);
        let end = END.load(Acquire);
        let next = NEXT.load(Acquire);
        assert_eq!(next, core::ptr::from_ref(value) as usize + size_of::<u64>());
        assert!(next != 0 && next <= end);
    }

    #[test]
    fn detach_drains_active_callback_and_preserves_other_owner() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = add_two as *const () as usize;
        let attach = |owner, id, cb| probes::try_attach(owner, id, addr, ENTRY, cb);
        assert_eq!(attach(2, 1, wait_for_detach), 1);
        assert_eq!(attach(2, 2, wait_for_detach), 2);
        assert_eq!(attach(3, 1, entered), 1);
        let site = find_site(addr).unwrap();
        let caller = std::thread::spawn(|| add_two(40));
        while !IN_CALLBACK.load(SeqCst) && !caller.is_finished() {
            std::thread::yield_now();
        }
        assert!(IN_CALLBACK.load(SeqCst));
        let (rc, removed) = probes::try_detach(2, addr, 0);
        let drained = !IN_CALLBACK.load(SeqCst);
        assert_eq!(caller.join().unwrap(), 42);
        assert_eq!(rc, 0);
        assert!(removed && drained);
        assert!(site.code.armed.load(Relaxed));
        assert_eq!(entries(site).count(), 1);
        let remaining = entries(site).next().unwrap();
        assert_eq!(remaining.owner, 3);
        assert!(remaining.enabled.load(SeqCst));
        assert_eq!(probes::try_detach(3, addr, 1), (0, true));
        assert!(!site.code.armed.load(Relaxed));
        assert!(entries(site).next().is_none());
    }

    #[test]
    fn entry_return_override_and_restore() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = add_one as *const () as usize;
        #[cfg(target_arch = "riscv64")]
        let addr = probes::riscv::split(addr);
        #[cfg(target_arch = "riscv64")]
        let before = SPLITS.load(Relaxed);
        let attach = |kind| {
            let cb = if kind == RETURN { returned } else { entered };
            probes::try_attach(1, kind, addr, kind, cb)
        };
        assert_eq!(attach(ENTRY), ENTRY);
        let writer = Writer::try_lock().unwrap();
        assert_eq!(attach(RETURN), -os::EBUSY);
        assert_eq!(probes::try_detach(1, addr, ENTRY), (-os::EBUSY, false));
        drop(writer);
        assert_eq!(attach(RETURN), RETURN);
        assert_eq!(attach(OVERRIDE), -os::EEXIST);
        probes::workers(4, |_| {
            for _ in 0..100 {
                assert_eq!(add_one(41), 42);
            }
        });
        assert_eq!(HITS.load(Relaxed), 800);
        assert_eq!(probes::try_detach(1, addr, 0), (0, true));
        assert_eq!(attach(OVERRIDE), OVERRIDE);
        assert_eq!(add_one(41), 123);
        assert_eq!(probes::try_detach(1, addr, 0), (0, true));
        assert_eq!(add_one(41), 42);
        assert_eq!(HITS.load(Relaxed), 801);
        #[cfg(target_arch = "riscv64")]
        assert_eq!(SPLITS.load(Relaxed), before + 4);
    }
}
