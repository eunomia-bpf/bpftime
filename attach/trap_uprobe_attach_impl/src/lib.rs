// SPDX-License-Identifier: MIT
#![no_std]
use bpftime_attach_base::{register_helpers, release};
use bpftime_attach_common::linux::{MappedRegion, OwnedFd};
use bpftime_attach_common::Addr as Ptr;
#[cfg(test)]
use bpftime_runtime::with_attach_writer;
use bpftime_runtime::{
    return_if, some_or_return, Dispatch, Ops, Points, Register, Run, UPROBE_TYPES,
};
use core::ptr::{from_ref, null, null_mut};
use core::sync::atomic::{Ordering::*, *};
use patch::{Code, Instruction};

#[cfg_attr(target_arch = "riscv64", path = "riscv64.rs")]
#[cfg_attr(target_arch = "x86_64", path = "x86_64.rs")]
#[cfg_attr(target_arch = "aarch64", path = "aarch64.rs")]
mod arch;
mod os;
mod patch;
mod signal;
mod state;

const ENTRY: i32 = 6;
const RETURN: i32 = 7;
const OVERRIDE: i32 = 1008;
#[cfg(test)]
const REPLACE: i32 = 1009;
#[cfg(all(test, target_arch = "riscv64"))]
static SPLITS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static EXHAUSTED: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static FAILURES: AtomicU64 = AtomicU64::new(0);

// Signal dispositions and continuation records outlive detach.
#[allow(unsafe_code)]
fn retain<T: 'static>(value: T) -> Result<&'static T, i32> {
    let p = bpftime_runtime::local(value)?;
    Ok(unsafe { p.as_ref() })
}

// Displaced instructions can still be executing after detach. Only the code
// and its continuation survive forever. Publish the dispatch pointer once
// arming succeeds, so a failed first install never pins an empty target.
static CODE: AtomicPtr<Code> = AtomicPtr::new(null_mut());
static POINTS: Points<Option<&'static Code>> = Points::new();

#[allow(unsafe_code)]
fn code_for(pc: usize) -> Option<&'static Code> {
    let first = unsafe { CODE.load(Acquire).as_ref() };
    core::iter::successors(first, |c| c.older).find(|c| c.matches(pc))
}

#[allow(unsafe_code)]
unsafe fn arm(
    addr: usize,
    calls: &Dispatch,
    mut old: Option<&'static Code>,
) -> Result<&'static Code, i32> {
    old.map(Code::repair).transpose()?;
    if !old.is_some_and(|c| c.armed.get()) {
        let (insn, prot) = unsafe { patch::decode(addr) }?;
        if old.is_none_or(|c| c.insn != insn) {
            let code = retain(Code::new(addr, insn, prot)?)?;
            CODE.store(from_ref(code).cast_mut(), Release);
            old = Some(code);
        }
    }
    let code = old.ok_or(-os::EIO)?;
    unsafe { code.write(true) }.inspect_err(|_| {
        if code.armed.get() {
            let _ = unsafe { code.write(false) };
        }
    })?;
    code.calls.store(from_ref(calls).cast_mut(), Release);
    Ok(code)
}

#[cfg(test)]
use bpftime_attach_common::Str;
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
        use bpftime_runtime::bpftime_callback_state;
        let state = some_or_return!(bpftime_callback_state().as_ref(), -os::EINVAL as u64);
        let cb = &state.override_cb;
        some_or_return!(cb.set, -os::EINVAL as u64)(cb.data, 0, value);
    }
    0
}

/// # Safety
/// Register once with a live, exclusive attachment context.
#[allow(unsafe_code)]
pub unsafe fn register(ctx: Ptr) -> i32 {
    use bpftime_attach_common::uprobe::bpftime_uprobe_parse;
    unsafe {
        Ops {
            attach: Some(bpftime_trap_arm),
            detach: Some(bpftime_trap_remove),
            parse: Some(bpftime_uprobe_parse),
            free: Some(release),
            signal: true,
            helpers: Some(signal::helpers),
            ..Ops::default()
        }
        .install(ctx, &UPROBE_TYPES, ctx, Some(|| {}))
    }
}
#[cfg_attr(trap_fixture, no_mangle)]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_trap_arm(_: Ptr, run: Run, data: Ptr, addr: Ptr, ty: i32) -> i32 {
    let invalid = addr.is_null() || data.is_null() || !UPROBE_TYPES.contains(&ty);
    return_if!(invalid, -os::EINVAL);
    if let Err(e) = signal::install() {
        return e;
    }
    // A failed permission restore can leave only a retryable removal.
    // Check before Points can share the site, even for the same probe type.
    let old = code_for(addr as usize);
    if old.is_some_and(|c| !c.armed.get() && !c.calls.load(Relaxed).is_null()) {
        return -os::EIO;
    }
    let install = |slot: &mut Option<&'static Code>, calls: &Dispatch, previous: Option<i32>| {
        if let Some(kind) = previous {
            let conflict = ty.max(kind) >= OVERRIDE;
            return (if conflict { -os::EEXIST } else { 0 }, false);
        }
        let rc = unsafe { arm(addr as usize, calls, old) }.map(|code| *slot = Some(code));
        (rc.err().unwrap_or(0), false)
    };
    unsafe { POINTS.attach((addr, 0), ty, (run, data), install) }.unwrap_or_else(|e| e)
}

#[cfg_attr(trap_fixture, no_mangle)]
#[allow(unsafe_code)]
extern "C" fn bpftime_trap_remove(_: Ptr, id: i32) -> i32 {
    unsafe {
        POINTS.detach(id, |slot, _, last| {
            return_if!(!last, 0);
            let code = some_or_return!(*slot, -os::ENOENT);
            if let Err(e) = code.write(false) {
                return e;
            }
            code.calls.store(null_mut(), Release);
            0
        })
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

#[cfg(test)]
fn address(f: extern "C" fn(u64) -> u64) -> usize {
    f as usize
}

#[test]
fn busy_detach_keeps_probe_active() {
    let _registry = REGISTRY.lock().unwrap();
    use probes::{add_one, arm, count, detach, HITS};
    let addr = address(add_one);
    HITS.store(0, Relaxed);
    let id = arm(addr, ENTRY, count);
    let code = code_for(addr).unwrap();
    let result = tests::calls(addr).with_lease(|| probes::remove(id));
    assert_eq!(result, -os::EBUSY);
    assert!(code.armed.get());
    assert_eq!(add_one(7), 8);
    detach(id);
    assert_eq!(HITS.load(Relaxed), 1);
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use probes::{detach, remove};
    static RELEASE: AtomicBool = AtomicBool::new(false);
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
        while !RELEASE.load(Acquire) {
            core::hint::spin_loop();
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

    pub(super) fn calls(addr: usize) -> &'static Dispatch {
        unsafe {
            code_for(addr)
                .unwrap()
                .calls
                .load(Acquire)
                .as_ref()
                .unwrap()
        }
    }

    #[test]
    fn retire_after_fork_discards_inherited_readers_and_writer() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = address(add_two);
        let id = probes::arm(addr, ENTRY, probes::count);
        calls(addr).with_lease(|| {
            with_attach_writer(|| {
                std::thread::spawn(move || unsafe {
                    let pid = fork();
                    if pid == 0 {
                        alarm(2);
                        let before = probes::HITS.load(Relaxed);
                        let ok = add_two(40) == 42
                            && probes::HITS.load(Relaxed) == before
                            && with_attach_writer(|| ()).is_none();
                        _exit(i32::from(!ok));
                    }
                    wait_for_child(pid);
                })
                .join()
                .unwrap();
                assert!(with_attach_writer(|| ()).is_none());
            })
            .unwrap();
            assert_eq!(remove(id), -os::EBUSY);
        });
        let before = probes::HITS.load(Relaxed);
        assert_eq!(add_two(40), 42);
        assert_eq!(probes::HITS.load(Relaxed), before + 1);
        assert_eq!(remove(id), 0);
    }

    #[test]
    fn fork_preserves_only_calling_thread_frames_until_unwind() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = address(add_two);
        static FORK_PID: AtomicI32 = AtomicI32::new(-1);
        static ID: AtomicI32 = AtomicI32::new(0);
        unsafe {
            let id = probes::arm(addr, ENTRY, |_| {
                let addr = address(add_two);
                let pid = calls(addr).with_lease(|| fork());
                if pid == 0 {
                    alarm(2);
                    // The nested lease has unwound, but dispatch still owns one.
                    if remove(ID.load(Relaxed)) != -os::EBUSY {
                        _exit(1);
                    }
                }
                FORK_PID.store(pid, Relaxed);
                0
            });
            ID.store(id, Relaxed);
            // Fork with a second thread holding a lease on this exact point.
            let done = AtomicBool::new(false);
            let ready = std::sync::Barrier::new(2);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    calls(addr).with_lease(|| {
                        ready.wait();
                        while !done.load(Acquire) {
                            std::thread::yield_now();
                        }
                    })
                });
                ready.wait();
                let result = add_two(40);
                let pid = FORK_PID.load(Relaxed);
                if pid == 0 {
                    _exit(i32::from(result != 42 || remove(id) != 0));
                }
                done.store(true, Release);
                wait_for_child(pid);
                assert_eq!(result, 42);
            });
            assert_eq!(remove(id), 0);
        }
    }

    #[test]
    fn retained_records_have_independent_aligned_storage() {
        let _registry = REGISTRY.lock().unwrap();
        let first = retain(42_u64).unwrap();
        let second = retain([1u64; 8192]).unwrap();
        assert!(from_ref(first).is_aligned());
        assert!(from_ref(second).is_aligned());
        assert_eq!(*first, 42);
        assert_eq!(second[8191], 1);
    }

    #[test]
    fn detach_drains_active_callback_and_preserves_other_owner() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = address(add_two);
        let first = probes::arm(addr, ENTRY, wait_for_detach);
        let second = probes::arm(addr, ENTRY, wait_for_detach);
        let other = probes::arm(addr, ENTRY, entered);
        let code = code_for(addr).unwrap();
        let caller = std::thread::spawn(|| add_two(40));
        while !IN_CALLBACK.load(SeqCst) && !caller.is_finished() {
            std::thread::yield_now();
        }
        assert!(IN_CALLBACK.load(SeqCst));
        let busy = remove(first);
        RELEASE.store(true, Release);
        assert_eq!(caller.join().unwrap(), 42);
        assert_eq!(busy, -os::EBUSY);
        assert!(!IN_CALLBACK.load(SeqCst));
        detach(first);
        detach(second);
        assert!(code.armed.get());
        assert_eq!(remove(first), -os::ENOENT);
        assert_eq!(remove(second), -os::ENOENT);
        let hits = HITS.load(Relaxed);
        assert_eq!(add_two(41), 43);
        assert_eq!(HITS.swap(hits, Relaxed), hits + 1);
        detach(other);
        assert!(!code.armed.get());
        assert_eq!(remove(other), -os::ENOENT);
    }

    #[test]
    fn entry_return_override_and_restore() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = address(add_one);
        #[cfg(target_arch = "riscv64")]
        let addr = probes::riscv::split(addr);
        #[cfg(target_arch = "riscv64")]
        let before = SPLITS.load(Relaxed);
        let attach = |kind| {
            let cb = if kind == RETURN { returned } else { entered };
            probes::try_attach(addr, kind, cb)
        };
        let entry = attach(ENTRY);
        assert!(entry > 0);
        with_attach_writer(|| {
            assert_eq!(attach(RETURN), -os::EBUSY);
            assert_eq!(remove(entry), -os::EBUSY);
        })
        .unwrap();
        let leave = attach(RETURN);
        assert!(leave > 0 && leave != entry);
        assert_eq!(attach(OVERRIDE), -os::EEXIST);
        probes::workers(4, |_| {
            for _ in 0..100 {
                assert_eq!(add_one(41), 42);
            }
        });
        assert_eq!(HITS.load(Relaxed), 800);
        detach(entry);
        detach(leave);
        let filter = attach(OVERRIDE);
        assert!(filter > 0);
        assert_eq!(add_one(41), 123);
        detach(filter);
        assert_eq!(add_one(41), 42);
        assert_eq!(HITS.load(Relaxed), 801);
        #[cfg(target_arch = "riscv64")]
        assert_eq!(SPLITS.load(Relaxed), before + 4);
    }
}
