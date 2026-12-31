// SPDX-License-Identifier: MIT
#![cfg_attr(not(test), deny(clippy::expect_used))]
#![no_std]
use bpftime_attach_common::UprobeRead;
use bpftime_runtime::linux as os;
#[cfg(any(test, trap_fixture))]
use bpftime_runtime::with_attach_writer;
use bpftime_runtime::{
    linux::MappedRegion, register_attach, return_if, some_or_return, Addr as Ptr, Attach,
    AttachGuard, Callback, Dispatch, HelperList, Points, ATTACH_SIGNAL, ATTACH_UPROBE,
    UPROBE_TYPES,
};
use core::ptr::{from_ref, null_mut};
use core::sync::atomic::{Ordering::*, *};
use patch::{code_for, retain, Code};

mod arch;
mod patch;
mod signal;
mod state;

const ENTRY: i32 = UPROBE_TYPES[0];
const RETURN: i32 = UPROBE_TYPES[1];
const OVERRIDE: i32 = UPROBE_TYPES[2];
#[cfg(test)]
const REPLACE: i32 = UPROBE_TYPES[3];

#[cfg(all(test, target_arch = "riscv64"))]
static SPLITS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static EXHAUSTED: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static FAILURES: AtomicU64 = AtomicU64::new(0);

static POINTS: Points<Option<&'static Code>> = Points::new();

#[cfg(test)]
#[path = "../tests/unit/api_test.rs"]
mod api;
#[cfg(trap_fixture)]
#[path = "../tests/common/audit.rs"]
mod audit;

#[cfg(any(test, trap_fixture))]
#[cfg_attr(trap_fixture, no_mangle)]
extern "C" fn set_result(value: u64) -> u64 {
    bpftime_runtime::set_override(value) as i64 as u64
}

struct Trap;

impl UprobeRead for Trap {
    fn read_uprobe(arg: Option<u32>) -> Option<u64> {
        signal::value(arg)
    }
}

impl Attach for Trap {
    fn attach(&self, g: &mut AttachGuard, cb: Callback, addr: usize, ty: i32) -> Result<i32, i32> {
        return_if!(addr == 0 || !UPROBE_TYPES.contains(&ty), Err(-os::EINVAL));
        signal::install()?;
        // A failed permission restore can leave only a retryable removal.
        // Check before Points can share the site, even for the same probe type.
        let old = code_for(addr);
        let busy = old.is_some_and(|c| !c.armed.get() && c.calls().is_some());
        return_if!(busy, Err(-os::EIO));
        POINTS.attach(g, (addr, 0), ty, cb, |slot, calls, prev| {
            let rc = match prev {
                Some(k) if ty.max(k) >= OVERRIDE => -os::EEXIST,
                Some(_) => 0,
                None => Code::prepare(addr, old)
                    .map_or_else(|e| e, |c| slot.insert(c).write(Some(calls))),
            };
            (rc, false)
        })
    }
    fn detach(&self, g: &mut AttachGuard, id: i32) -> i32 {
        POINTS.detach(g, id, |slot, _, last| {
            return_if!(!last, 0);
            some_or_return!(*slot, -os::ENOENT).write(None)
        })
    }
    fn flags(&self) -> u8 {
        ATTACH_SIGNAL | ATTACH_UPROBE
    }
    fn helpers(&self) -> HelperList {
        Self::HELPERS
    }
}

pub fn register(ctx: Ptr) -> i32 {
    register_attach(ctx, &UPROBE_TYPES, &Trap)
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
fn registry() -> std::sync::MutexGuard<'static, ()> {
    REGISTRY.lock().expect("lock")
}

#[test]
fn busy_detach_keeps_probe_active() {
    let _registry = registry();
    use probes::{add_one, arm, count, detach, HITS};
    let addr = add_one as Ptr as usize;
    HITS.store(0, Relaxed);
    let id = arm(addr, ENTRY, count);
    let code = code_for(addr).expect("code");
    assert_eq!(
        tests::calls(addr).with_lease(|| probes::remove(id)),
        -os::EBUSY
    );
    assert!(code.armed.get() && add_one(7) == 8);
    detach(id);
    assert_eq!(HITS.load(Relaxed), 1);
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use probes::{detach, remove};
    unsafe extern "C" {
        pub(super) fn fork() -> i32;
        safe fn alarm(seconds: u32) -> u32;
        fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
        pub(super) fn _exit(status: i32) -> !;
    }

    pub(super) fn wait_for_child(pid: i32) {
        let mut status = 0;
        assert!(pid > 0 && unsafe { waitpid(pid, &mut status, 0) } == pid && status == 0);
    }

    pub(super) fn in_forked_child(check: impl FnOnce() -> bool + Send) {
        std::thread::scope(|s| {
            s.spawn(move || unsafe {
                let pid = fork();
                if pid == 0 {
                    alarm(2);
                    _exit(i32::from(!check()));
                }
                wait_for_child(pid);
            })
            .join()
            .expect("join");
        });
    }

    static RELEASE: AtomicBool = AtomicBool::new(false);
    static IN_CALLBACK: AtomicBool = AtomicBool::new(false);
    use probes::HITS;

    fn wait_for_detach(_: &arch::Regs) -> i32 {
        IN_CALLBACK.store(true, SeqCst);
        while !RELEASE.load(Acquire) {
            core::hint::spin_loop();
        }
        IN_CALLBACK.store(false, SeqCst);
        0
    }

    fn entered(r: &arch::Regs) -> i32 {
        if arch::arg(r, 0) == Some(41) && add_one(1) == 2 {
            HITS.fetch_add(1, Relaxed);
        }
        0
    }

    fn returned(r: &arch::Regs) -> i32 {
        if arch::retval(r) == 42 {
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
        code_for(addr).expect("code").calls().expect("calls")
    }

    #[test]
    fn retire_after_fork_discards_inherited_readers_and_writer() {
        let _registry = REGISTRY.lock().expect("lock");
        let addr = add_two as Ptr as usize;
        let id = probes::arm(addr, ENTRY, probes::count);
        calls(addr).with_lease(|| {
            with_attach_writer(|_| {
                in_forked_child(|| {
                    let b = HITS.load(Relaxed);
                    add_two(40) == 42
                        && HITS.load(Relaxed) == b
                        && with_attach_writer(|_| ()).is_none()
                });
                assert!(with_attach_writer(|_| ()).is_none());
            })
            .expect("writer");
            assert_eq!(remove(id), -os::EBUSY);
        });
        let b = HITS.load(Relaxed);
        assert_eq!(
            (add_two(40), HITS.load(Relaxed), remove(id)),
            (42, b + 1, 0)
        );
    }

    #[test]
    fn fork_preserves_only_calling_thread_frames_until_unwind() {
        let _registry = REGISTRY.lock().expect("lock");
        static FORK_PID: AtomicI32 = AtomicI32::new(-1);
        static ID: AtomicI32 = AtomicI32::new(0);
        let addr = add_two as Ptr as usize;
        let id = probes::arm(addr, ENTRY, |_: &arch::Regs| unsafe {
            let pid = calls(add_two as Ptr as usize).with_lease(|| fork());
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
        let (done, ready) = (AtomicBool::new(false), std::sync::Barrier::new(2));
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
            let (result, pid) = (add_two(40), FORK_PID.load(Relaxed));
            if pid == 0 {
                unsafe { _exit(i32::from(result != 42 || remove(id) != 0)) };
            }
            done.store(true, Release);
            wait_for_child(pid);
            assert_eq!(result, 42);
        });
        assert_eq!(remove(id), 0);
    }

    #[test]
    fn retained_records_have_independent_aligned_storage() {
        let _registry = REGISTRY.lock().expect("lock");
        let first = retain(42_u64).expect("retain");
        let second = retain([1u64; 8192]).expect("retain");
        assert!(from_ref(first).is_aligned() && from_ref(second).is_aligned());
        assert_eq!((*first, second[8191]), (42, 1));
    }

    #[test]
    fn detach_drains_active_callback_and_preserves_other_owner() {
        let _registry = REGISTRY.lock().expect("lock");
        let addr = add_two as Ptr as usize;
        let first = probes::arm(addr, ENTRY, wait_for_detach);
        let second = probes::arm(addr, ENTRY, wait_for_detach);
        let other = probes::arm(addr, ENTRY, entered);
        let code = code_for(addr).expect("code");
        let caller = std::thread::spawn(|| add_two(40));
        while !IN_CALLBACK.load(SeqCst) && !caller.is_finished() {
            std::thread::yield_now();
        }
        let busy = remove(first);
        RELEASE.store(true, Release);
        assert_eq!(
            (caller.join().expect("join"), busy, IN_CALLBACK.load(SeqCst)),
            (42, -os::EBUSY, false)
        );
        detach(first);
        detach(second);
        assert!(code.armed.get());
        assert_eq!((remove(first), remove(second)), (-os::ENOENT, -os::ENOENT));
        let hits = HITS.load(Relaxed);
        assert_eq!((add_two(41), HITS.swap(hits, Relaxed)), (43, hits + 1));
        detach(other);
        assert!(!code.armed.get() && remove(other) == -os::ENOENT);
    }

    #[test]
    fn entry_return_override_and_restore() {
        let _registry = REGISTRY.lock().expect("lock");
        let addr = add_one as Ptr as usize;
        #[cfg(target_arch = "riscv64")]
        let (addr, before) = (probes::riscv::split(addr), SPLITS.load(Relaxed));
        let attach = |k| probes::try_attach(addr, k, if k == RETURN { returned } else { entered });
        let hits = HITS.load(Relaxed);
        let entry = attach(ENTRY);
        assert!(entry > 0);
        with_attach_writer(|_| {
            assert_eq!((attach(RETURN), remove(entry)), (-os::EBUSY, -os::EBUSY))
        })
        .expect("writer");
        let leave = attach(RETURN);
        assert!(leave > 0 && leave != entry && attach(OVERRIDE) == -os::EEXIST);
        probes::workers(4, |_| {
            for _ in 0..100 {
                assert_eq!(add_one(41), 42);
            }
        });
        assert_eq!(HITS.load(Relaxed) - hits, 800);
        detach(entry);
        detach(leave);
        let filter = attach(OVERRIDE);
        assert!(filter > 0 && add_one(41) == 123);
        detach(filter);
        assert_eq!((add_one(41), HITS.load(Relaxed) - hits), (42, 801));
        #[cfg(target_arch = "riscv64")]
        assert_eq!(SPLITS.load(Relaxed), before + 4);
    }
}
