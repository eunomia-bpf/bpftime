// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
#[path = "../common/mod.rs"]
pub(super) mod common;
use super::*;
use arch::Regs;
use bpftime_attach_common::Helper;
use std::thread;
use std::time::{Duration, Instant};

pub(super) type Callback = fn(&Regs) -> i32;

pub(super) fn try_attach(addr: usize, kind: i32, cb: Callback) -> i32 {
    unsafe extern "C" fn run(data: Ptr, regs: Ptr, _: usize, _: *mut u64) -> i32 {
        return_if!(data.is_null() || regs.is_null(), -os::EINVAL);
        set_result(123);
        let callback: Callback = unsafe { core::mem::transmute(data) };
        callback(unsafe { &*regs.cast() })
    }
    with_attach_writer(|| unsafe {
        bpftime_trap_arm(null_mut(), run, cb as Ptr, addr as Ptr, kind)
    })
    .unwrap_or(-os::EBUSY)
}
pub(super) fn remove(id: i32) -> i32 {
    with_attach_writer(|| bpftime_trap_remove(null_mut(), id)).unwrap_or(-os::EBUSY)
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
pub(super) fn arm(addr: usize, kind: i32, cb: Callback) -> i32 {
    let id = retry(|| try_attach(addr, kind, cb));
    assert!(id > 0, "arm returned {id}");
    id
}
pub(super) fn detach(id: i32) {
    assert_eq!(retry(|| remove(id)), 0);
}

pub(super) static HITS: AtomicU64 = AtomicU64::new(0);
pub(super) fn count(_: &Regs) -> i32 {
    HITS.fetch_add(1, Relaxed);
    0
}

#[cfg(target_arch = "riscv64")]
#[path = "riscv_test.rs"]
pub(super) mod riscv;

pub(super) fn workers(n: u64, work: impl Fn(u64) + Sync) {
    thread::scope(|s| {
        let work = &work;
        for i in 0..n {
            s.spawn(move || work(i));
        }
    });
}

fn under_load(call: impl Fn(u64, u64) + Sync, exercise: impl FnOnce()) {
    let stop = AtomicBool::new(false);
    let ready = std::sync::Barrier::new(5);
    let calls = AtomicUsize::new(0);
    thread::scope(|s| {
        let worker = |id| {
            ready.wait();
            let mut i = 0;
            while !stop.load(Relaxed) {
                call(id, i);
                calls.fetch_add(1, Relaxed);
                i += 1;
            }
        };
        for i in 0..4 {
            s.spawn(move || worker(i));
        }
        ready.wait();
        let _stop = common::Stop(&stop);
        exercise();
    });
    assert!(calls.load(Relaxed) > 0);
}

fn cycles(addr: usize, cb: Callback, both: bool) {
    for _ in 0..200 {
        let entry = arm(addr, ENTRY, cb);
        let leave = both.then(|| arm(addr, RETURN, count));
        for _ in 0..200 {
            thread::yield_now();
        }
        detach(entry);
        if let Some(id) = leave {
            detach(id);
        }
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
    let addr = add_one as *const () as usize;
    for kind in [ENTRY, RETURN, OVERRIDE, REPLACE] {
        let id = arm(addr, kind, |_| {
            let helpers = bpftime_runtime::helper_entries(1);
            let entry = helpers.iter().find(|h| h.id == 173).unwrap();
            let get_func_ip: Helper = unsafe { core::mem::transmute(entry.func) };
            IP.store(unsafe { get_func_ip(0, 0, 0, 0, 0) }, Relaxed);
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
        || cycles(add_one as *const () as usize, count, true),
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
    let addr = mix as *const () as usize;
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
    static EXITS: AtomicU64 = AtomicU64::new(0);
    HITS.store(0, Relaxed);
    let addr = mix as *const () as usize;
    let entry_id = arm(addr, ENTRY, |r| {
        SUM_ARGS.fetch_add(arch::arg(r, 0).unwrap(), Relaxed);
        count(r)
    });
    let return_id = arm(addr, RETURN, |r| {
        SUM_RET.fetch_add(arch::retval(r), Relaxed);
        EXITS.fetch_add(1, Relaxed);
        0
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
    assert_eq!(HITS.load(Relaxed), 160_000);
    assert_eq!(EXITS.load(Relaxed), 160_000);
    assert_eq!(SUM_ARGS.load(Relaxed), args.load(Relaxed));
    assert_eq!(SUM_RET.load(Relaxed), rets.load(Relaxed));
}

extern "C" {
    fn malloc(size: usize) -> Ptr;
    fn free(p: Ptr);
    fn dlsym(handle: Ptr, name: Str) -> Ptr;
}
#[inline(never)]
extern "C" fn allocate(n: usize) -> Ptr {
    common::probe_point();
    unsafe { malloc(n) }
}

#[test]
fn allocator_stress_and_slot_reuse() {
    let _guard = REGISTRY.lock().unwrap();
    let addr = allocate as *const () as usize;
    static EXITS: AtomicU64 = AtomicU64::new(0);
    HITS.store(0, Relaxed);
    let entry_id = arm(addr, ENTRY, count);
    let return_id = arm(addr, RETURN, |_| {
        EXITS.fetch_add(1, Relaxed);
        0
    });
    under_load(
        |_, _| unsafe { free(allocate(64)) },
        || thread::sleep(Duration::from_millis(500)),
    );
    assert!(HITS.load(Relaxed) > 0);
    assert_eq!(HITS.swap(0, Relaxed), EXITS.swap(0, Relaxed));
    let before = EXHAUSTED.load(Relaxed);
    for _ in 0..160 {
        workers(8, |_| {
            for _ in 0..2 {
                unsafe { free(allocate(32)) }
            }
        });
    }
    detach(entry_id);
    detach(return_id);
    assert_eq!(HITS.load(Relaxed), 2560);
    assert_eq!(EXITS.load(Relaxed), 2560);
    assert_eq!(EXHAUSTED.load(Relaxed), before);
}

#[test]
fn recursive_malloc() {
    let _guard = REGISTRY.lock().unwrap();
    let addr = unsafe { dlsym(null_mut(), c"malloc".as_ptr()) } as usize;
    assert_ne!(addr, 0);
    // Some libc entry instructions cannot be relocated.
    if unsafe { patch::decode(addr) }.is_err() {
        return;
    }
    static EXITS: AtomicU64 = AtomicU64::new(0);
    HITS.store(0, Relaxed);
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
    workers(4, |_| {
        for _ in 0..1000 {
            once()
        }
    });
    detach(entry_id);
    detach(return_id);
    assert!(HITS.load(Relaxed) >= 4000);
    assert!(EXITS.load(Relaxed) >= 4000);
    once();
}

#[test]
fn reentry() {
    let _guard = REGISTRY.lock().unwrap();
    static RESULT: AtomicU64 = AtomicU64::new(0);
    HITS.store(0, Relaxed);
    let addr = add_one as *const () as usize;
    let entry_id = arm(addr, ENTRY, |r| {
        RESULT.store(add_one(arch::arg(r, 0).unwrap() * 10), Relaxed);
        count(r)
    });
    assert_eq!(add_one(1), 2);
    assert_eq!(HITS.load(Relaxed), 1);
    assert_eq!(RESULT.load(Relaxed), 11);
    detach(entry_id);
}

#[test]
fn chain_sigtrap() {
    let _guard = REGISTRY.lock().unwrap();
    static HOST: AtomicU64 = AtomicU64::new(0);
    extern "C" fn host(_: i32, _: *mut os::SigInfo, _: Ptr) {
        HOST.fetch_add(1, Relaxed);
    }
    unsafe {
        let mut action: os::SigAction = core::mem::zeroed();
        let mut saved = core::mem::zeroed();
        action.sa_sigaction = host as *const () as usize;
        action.sa_flags = os::SA_SIGINFO;
        assert_eq!(os::sigaction(os::SIGTRAP, &action, &mut saved), 0);
        HITS.store(0, Relaxed);
        let addr = add_one as *const () as usize;
        let entry_id = arm(addr, ENTRY, count);
        assert_eq!(add_one(1), 2);
        assert_eq!(HITS.load(Relaxed), 1);
        assert_eq!(HOST.load(Relaxed), 0);
        os::raise(os::SIGTRAP);
        assert_eq!(HOST.load(Relaxed), 1);
        assert_eq!(add_one(2), 3);
        assert_eq!(HITS.load(Relaxed), 2);
        detach(entry_id);
        assert_eq!(add_one(3), 4);
        assert_eq!(HITS.load(Relaxed), 2);
        os::raise(os::SIGTRAP);
        assert_eq!(HOST.load(Relaxed), 2);
        assert_eq!(os::sigaction(os::SIGTRAP, &saved, null_mut()), 0);
    }
}
