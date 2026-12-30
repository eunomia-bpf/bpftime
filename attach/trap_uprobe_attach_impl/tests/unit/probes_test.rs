// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
#[path = "../common/mod.rs"]
pub(super) mod common;
use super::*;
use arch::Regs;
use std::thread;
use std::time::{Duration, Instant};

type Helper = unsafe extern "C" fn(u64, u64, u64, u64, u64) -> u64;
pub(super) type CallbackFn = fn(&Regs) -> i32;

pub(super) fn attach_cb(addr: usize, kind: i32, cb: Callback) -> i32 {
    with_attach_writer(|g| Trap.attach(g, cb, addr, kind).unwrap_or_else(|e| e))
        .unwrap_or(-os::EBUSY)
}
pub(super) fn try_attach(addr: usize, kind: i32, cb: CallbackFn) -> i32 {
    fn run(data: usize, regs: &mut [u8]) -> Result<u64, i32> {
        return_if!(data == 0 || regs.is_empty(), Err(-os::EINVAL));
        set_result(123);
        let rc = unsafe { core::mem::transmute::<usize, CallbackFn>(data)(&*regs.as_ptr().cast()) };
        (rc >= 0).then_some(0).ok_or(rc)
    }
    attach_cb(addr, kind, Callback::Fn(run, cb as usize))
}
pub(super) fn remove(id: i32) -> i32 {
    with_attach_writer(|g| Trap.detach(g, id)).unwrap_or(-os::EBUSY)
}

fn retry(mut op: impl FnMut() -> i32) -> i32 {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let rc = op();
        if rc != -os::EBUSY {
            return rc;
        }
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
}
pub(super) fn arm(addr: usize, kind: i32, cb: CallbackFn) -> i32 {
    let id = retry(|| try_attach(addr, kind, cb));
    assert!(id > 0, "arm returned {id}");
    id
}
pub(super) fn detach(id: i32) {
    assert_eq!(retry(|| remove(id)), 0);
}

static EXITS: AtomicU64 = AtomicU64::new(0);
pub(super) static HITS: AtomicU64 = AtomicU64::new(0);
fn count_exit(_: &Regs) -> i32 {
    EXITS.fetch_add(1, Relaxed);
    0
}
fn reset_counts() {
    HITS.store(0, Relaxed);
    EXITS.store(0, Relaxed);
}

pub(super) fn count(_: &Regs) -> i32 {
    HITS.fetch_add(1, Relaxed);
    0
}

#[cfg(target_arch = "riscv64")]
#[path = "riscv_test.rs"]
pub(super) mod riscv;

pub(super) fn workers(n: u64, work: impl Fn(u64) + Sync) {
    let w = &work;
    thread::scope(|s| (0..n).for_each(|i| _ = s.spawn(move || w(i))));
}

use common::under_load;

fn cycles(addr: usize, cb: CallbackFn, both: bool) {
    for _ in 0..200 {
        let entry = arm(addr, ENTRY, cb);
        let leave = both.then(|| arm(addr, RETURN, count));
        (0..200).for_each(|_| thread::yield_now());
        detach(entry);
        leave.into_iter().for_each(detach);
    }
}

#[inline(never)]
pub(super) extern "C" fn add_one(x: u64) -> u64 {
    common::probe_point();
    x + 1
}

#[test]
fn get_func_ip_reports_probe_address() {
    let _guard = REGISTRY.lock().unwrap();
    static IP: AtomicU64 = AtomicU64::new(0);
    let addr = add_one as Ptr as usize;
    for kind in [ENTRY, RETURN, OVERRIDE, REPLACE] {
        let id = arm(addr, kind, |_| {
            let entry = bpftime_runtime::helper_entries(1)
                .iter()
                .find(|h| h.id == 173)
                .unwrap();
            unsafe {
                let get_func_ip: Helper = core::mem::transmute(entry.func);
                IP.store(get_func_ip(0, 0, 0, 0, 0), Relaxed);
            }
            0
        });
        add_one(41);
        detach(id);
        assert_eq!(IP.swap(0, Relaxed), addr as u64, "kind {kind}");
    }
}

#[test]
fn concurrent_patch() {
    let _guard = REGISTRY.lock().unwrap();
    under_load(
        |_, _| assert_eq!(add_one(42), 43),
        || cycles(add_one as Ptr as usize, count, true),
    );
    assert_eq!(add_one(99), 100);
}

#[inline(never)]
extern "C" fn mix(a: u64, b: u64) -> u64 {
    common::probe_point();
    a ^ (b << 1)
}

#[test]
fn hot_detach() {
    let _guard = REGISTRY.lock().unwrap();
    let addr = mix as Ptr as usize;
    under_load(
        |_, i| assert_eq!(mix(i, i + 1), i ^ ((i + 1) << 1)),
        || {
            for _ in 0..50 {
                HITS.store(0, Relaxed);
                let entry_id = arm(addr, ENTRY, count);
                let return_id = arm(addr, RETURN, count);
                let deadline = Instant::now() + Duration::from_secs(2);
                while HITS.load(Relaxed) == 0 && Instant::now() < deadline {
                    thread::yield_now();
                }
                detach(entry_id);
                detach(return_id);
                assert!(HITS.load(Relaxed) > 0);
            }
        },
    );
}

#[test]
fn contention() {
    let _guard = REGISTRY.lock().unwrap();
    static SUM_ARGS: AtomicU64 = AtomicU64::new(0);
    static SUM_RET: AtomicU64 = AtomicU64::new(0);
    reset_counts();
    let addr = mix as Ptr as usize;
    let entry_id = arm(addr, ENTRY, |r| {
        SUM_ARGS.fetch_add(arch::arg(r, 0).unwrap(), Relaxed);
        count(r)
    });
    let return_id = arm(addr, RETURN, |r| {
        SUM_RET.fetch_add(arch::retval(r), Relaxed);
        count_exit(r)
    });
    let args = AtomicU64::new(0);
    let rets = AtomicU64::new(0);
    workers(8, |t| {
        for i in 0..20_000 {
            let a = t * 20_000 + i;
            let r = mix(a, i);
            assert_eq!(r, a ^ (i << 1));
            args.fetch_add(a, Relaxed);
            rets.fetch_add(r, Relaxed);
        }
    });
    detach(entry_id);
    detach(return_id);
    assert_eq!(
        (HITS.load(Relaxed), EXITS.load(Relaxed)),
        (160_000, 160_000)
    );
    assert_eq!(SUM_ARGS.load(Relaxed), args.load(Relaxed));
    assert_eq!(SUM_RET.load(Relaxed), rets.load(Relaxed));
}

extern "C" {
    fn malloc(size: usize) -> Ptr;
    fn free(p: Ptr);
}
#[inline(never)]
extern "C" fn allocate(n: usize) -> Ptr {
    common::probe_point();
    unsafe { malloc(n) }
}

#[test]
fn allocator_stress_and_slot_reuse() {
    let _guard = REGISTRY.lock().unwrap();
    let addr = allocate as Ptr as usize;
    reset_counts();
    let entry_id = arm(addr, ENTRY, count);
    let return_id = arm(addr, RETURN, count_exit);
    under_load(
        |_, _| unsafe { free(allocate(64)) },
        || thread::sleep(Duration::from_millis(500)),
    );
    assert!(HITS.load(Relaxed) > 0);
    assert_eq!(HITS.swap(0, Relaxed), EXITS.swap(0, Relaxed));
    let before = EXHAUSTED.load(Relaxed);
    for _ in 0..160 {
        workers(8, |_| {
            [(); 2]
                .into_iter()
                .for_each(|_| unsafe { free(allocate(32)) })
        });
    }
    detach(entry_id);
    detach(return_id);
    assert_eq!((HITS.load(Relaxed), EXITS.load(Relaxed)), (2560, 2560));
    assert_eq!(EXHAUSTED.load(Relaxed), before);
}

#[test]
fn recursive_malloc() {
    let _guard = REGISTRY.lock().unwrap();
    let addr =
        unsafe { bpftime_attach_common::linux::dlsym(null_mut(), c"malloc".as_ptr()) } as usize;
    assert_ne!(addr, 0);
    // Some libc entry instructions cannot be relocated.
    if patch::decode(addr).is_err() {
        return;
    }
    reset_counts();
    let entry_id = arm(addr, ENTRY, |r| {
        if arch::arg(r, 0) == Some(12345) {
            count(r);
        }
        unsafe { free(core::hint::black_box(malloc(64))) };
        0
    });
    let return_id = arm(addr, RETURN, |r| {
        if arch::retval(r) != 0 {
            EXITS.fetch_add(1, Relaxed);
        }
        0
    });
    let once = || unsafe {
        let p = core::hint::black_box(malloc(12345));
        assert!(!p.is_null());
        free(p);
    };
    workers(4, |_| (0..1000).for_each(|_| once()));
    detach(entry_id);
    detach(return_id);
    assert!(HITS.load(Relaxed) >= 4000 && EXITS.load(Relaxed) >= 4000);
    once();
}

#[test]
fn reentry() {
    let _guard = REGISTRY.lock().unwrap();
    static RESULT: AtomicU64 = AtomicU64::new(0);
    HITS.store(0, Relaxed);
    let entry_id = arm(add_one as Ptr as usize, ENTRY, |r| {
        RESULT.store(add_one(arch::arg(r, 0).unwrap() * 10), Relaxed);
        count(r)
    });
    assert_eq!(
        (add_one(1), HITS.load(Relaxed), RESULT.load(Relaxed)),
        (2, 1, 11)
    );
    detach(entry_id);
}

fn set_sigtrap(
    handler: extern "C" fn(i32, *mut signal::SigInfo, Ptr),
    old: Option<&mut signal::SigAction>,
) {
    let mut action = signal::SigAction::default();
    action.sa_sigaction = handler as Ptr as usize;
    action.sa_flags = bpftime_runtime::sys::abi::SA_SIGINFO;
    signal::sigtrap(Some(&action), old).unwrap();
}

#[test]
fn chain_sigtrap() {
    let _guard = REGISTRY.lock().unwrap();
    static HOST: AtomicU64 = AtomicU64::new(0);
    extern "C" fn host(_: i32, _: *mut signal::SigInfo, _: Ptr) {
        HOST.fetch_add(1, Relaxed);
    }
    let mut saved = signal::SigAction::default();
    set_sigtrap(host, Some(&mut saved));
    HITS.store(0, Relaxed);
    let entry_id = arm(add_one as Ptr as usize, ENTRY, count);
    assert_eq!(
        (add_one(1), HITS.load(Relaxed), HOST.load(Relaxed)),
        (2, 1, 0)
    );
    os::raise(bpftime_runtime::sys::abi::SIGTRAP);
    assert_eq!(
        (HOST.load(Relaxed), add_one(2), HITS.load(Relaxed)),
        (1, 3, 2)
    );
    detach(entry_id);
    assert_eq!((add_one(3), HITS.load(Relaxed)), (4, 2));
    os::raise(bpftime_runtime::sys::abi::SIGTRAP);
    assert_eq!(HOST.load(Relaxed), 2);
    signal::sigtrap(Some(&saved), None).unwrap();
}

#[test]
fn empty_return_trampoline_chains_sigtrap() {
    let _guard = REGISTRY.lock().unwrap();
    extern "C" fn host(_: i32, _: *mut signal::SigInfo, _: Ptr) {
        unsafe { tests::_exit(0) }
    }
    tests::in_forked_child(|| {
        set_sigtrap(host, None);
        signal::install().unwrap();
        signal::trampoline();
        false
    });
}
