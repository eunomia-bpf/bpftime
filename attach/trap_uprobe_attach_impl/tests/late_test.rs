// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
#![cfg(trap_module)]
mod common;
use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::{thread, time::Duration};

type Ptr = *mut c_void;
extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> Ptr;
    fn dlsym(handle: Ptr, name: *const c_char) -> Ptr;
    fn dlclose(handle: Ptr) -> i32;
}
#[inline(never)]
extern "C" fn target(value: u64, _worker: u64) -> u64 {
    common::probe_point();
    value + 1
}

type Helper = unsafe extern "C" fn(u64, u64, u64, u64, u64) -> u64;
type Set = unsafe extern "C" fn(u64) -> u64;
type Run = unsafe extern "C" fn(&Helpers, Ptr, usize, *mut u64) -> i32;
type Add = unsafe extern "C" fn(Ptr, Run, &Helpers, Ptr, i32) -> i32;
struct Helpers {
    arg: Helper,
    ret: Helper,
    set: Set,
}
static WORKERS: AtomicU64 = AtomicU64::new(0);
static RETURNS: AtomicU64 = AtomicU64::new(0);
unsafe extern "C" fn entry(h: &Helpers, _: Ptr, _: usize, _: *mut u64) -> i32 {
    let mut worker = 0u64;
    let mut v = 0u64;
    if unsafe { (h.arg)(0, 1, &raw mut worker as u64, 0, 0) } == 0
        && worker < 4
        && unsafe { (h.arg)(0, 99, &raw mut v as u64, 0, 0) } == -22i64 as u64
        && unsafe { (h.set)(1) } == -22i64 as u64
    {
        WORKERS.fetch_or(1 << worker, Relaxed);
    }
    0
}
unsafe extern "C" fn exit(h: &Helpers, _: Ptr, _: usize, _: *mut u64) -> i32 {
    let mut v = 0u64;
    if unsafe { (h.ret)(0, &raw mut v as u64, 0, 0, 0) } == 0 && v == 42 {
        RETURNS.fetch_add(1, Relaxed);
    }
    0
}

#[test]
fn late_injection() {
    let ready = std::sync::Barrier::new(5);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let name = concat!(env!("BPFTIME_TRAP_MODULE"), "\0").as_ptr().cast();
    assert!(unsafe { dlopen(name, 6) }.is_null()); // RTLD_NOW | RTLD_NOLOAD
    struct Library(Ptr);
    impl Drop for Library {
        fn drop(&mut self) {
            assert_eq!(unsafe { dlclose(self.0) }, 0);
        }
    }
    // Keep the fixture loaded until all scoped workers have joined.
    let library = std::cell::OnceCell::new();
    let helpers = std::cell::OnceCell::new();
    thread::scope(|s| unsafe {
        let workers = [0, 1, 2, 3].map(|i| {
            let (ready, stop) = (&ready, &stop);
            s.spawn(move || {
                ready.wait();
                while !stop.load(Relaxed) {
                    let p = std::hint::black_box(Box::new([0u8; 128]));
                    assert_eq!(
                        std::hint::black_box(target as extern "C" fn(u64, u64) -> u64)(41, i),
                        42
                    );
                    drop(p);
                }
            })
        });
        ready.wait();
        let guard = common::Stop(&stop);
        let dso = library.get_or_init(|| {
            let handle = dlopen(name, 2);
            assert!(!handle.is_null());
            Library(handle)
        });
        macro_rules! load {
            ($name:literal,$ty:ty) => {{
                let p = dlsym(dso.0, $name.as_ptr());
                assert!(!p.is_null());
                std::mem::transmute::<Ptr, $ty>(p)
            }};
        }
        let audit = load!(c"audit_calls", extern "C" fn(bool) -> u32);
        assert!(audit(true) > 0);
        let helpers = helpers.get_or_init(|| Helpers {
            arg: load!(c"bpftime_trap_get_func_arg", Helper),
            ret: load!(c"bpftime_trap_get_func_ret", Helper),
            set: load!(c"set_result", Set),
        });
        let owner = target as Ptr;
        let add = load!(c"bpftime_trap_arm", Add);
        let remove = load!(
            c"bpftime_trap_remove",
            unsafe extern "C" fn(Ptr, i32) -> i32
        );
        let ids = [(6, entry as Run), (7, exit as Run)].map(|(kind, cb)| {
            let id = add(owner, cb, helpers, target as Ptr, kind);
            assert!(id > 0);
            id
        });
        thread::sleep(Duration::from_millis(250));
        drop(guard);
        for worker in workers {
            worker.join().unwrap();
        }
        for id in ids {
            assert_eq!(remove(owner, id), 0);
        }
        assert_eq!(WORKERS.load(Relaxed), 15);
        assert!(RETURNS.load(Relaxed) > 0);
        assert_eq!(audit(false), 0);
    });
}
