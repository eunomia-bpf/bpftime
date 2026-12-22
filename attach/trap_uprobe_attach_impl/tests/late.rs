// SPDX-License-Identifier: MIT
#![cfg(trap_module)]
mod common;
use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::{ptr::null_mut, thread, time::Duration};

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

type Arg = unsafe extern "C" fn(u64, u32, &mut u64, u64, u64) -> u64;
type Ret = unsafe extern "C" fn(u64, &mut u64, u64, u64, u64) -> u64;
type Set = unsafe extern "C" fn(u64) -> u64;
type Run = unsafe extern "C" fn(&Helpers, u64, u64, u64, usize, *mut u64) -> i32;
type Add = unsafe extern "C" fn(Ptr, Ptr, i32, Run, &Helpers, extern "C" fn(Ptr), Ptr) -> i32;
struct Helpers {
    arg: Arg,
    ret: Ret,
    set: Set,
}
static WORKERS: AtomicU64 = AtomicU64::new(0);
static RETURNS: AtomicU64 = AtomicU64::new(0);
extern "C" fn keep(_: Ptr) {}
unsafe extern "C" fn entry(h: &Helpers, _: u64, _: u64, _: u64, _: usize, _: *mut u64) -> i32 {
    let mut worker = 0;
    let mut v = 0;
    if (h.arg)(0, 1, &mut worker, 0, 0) == 0
        && worker < 4
        && (h.arg)(0, 99, &mut v, 0, 0) == -22i64 as u64
        && (h.set)(1) == -22i64 as u64
    {
        WORKERS.fetch_or(1 << worker, Relaxed);
    }
    0
}
unsafe extern "C" fn exit(h: &Helpers, _: u64, _: u64, _: u64, _: usize, _: *mut u64) -> i32 {
    let mut v = 0;
    if (h.ret)(0, &mut v, 0, 0, 0) == 0 && v == 42 {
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
        let dso = dlopen(name, 2);
        assert!(!dso.is_null());
        macro_rules! load {
            ($name:literal,$ty:ty) => {{
                let p = dlsym(dso, $name.as_ptr());
                assert!(!p.is_null());
                std::mem::transmute::<Ptr, $ty>(p)
            }};
        }
        let audit = load!(c"audit_calls", extern "C" fn(bool) -> u32);
        assert!(audit(true) > 0);
        let helpers = helpers.get_or_init(|| Helpers {
            arg: load!(c"bpftime_trap_get_func_arg", Arg),
            ret: load!(c"bpftime_trap_get_func_ret", Ret),
            set: load!(c"set_result", Set),
        });
        let m = load!(c"open_manager", extern "C" fn() -> Ptr)();
        let add = load!(c"add_probe", Add);
        let ids = [(6, entry as Run), (7, exit as Run)].map(|(kind, cb)| {
            let id = add(m, target as Ptr, kind, cb, helpers, keep, null_mut());
            assert!(id > 0);
            id
        });
        thread::sleep(Duration::from_millis(250));
        drop(guard);
        for worker in workers {
            worker.join().unwrap();
        }
        for id in ids {
            assert_eq!(
                load!(c"remove_id", extern "C" fn(Ptr, i32) -> i32)(m, id),
                0
            );
        }
        load!(c"close_manager", extern "C" fn(Ptr))(m);
        assert_eq!(WORKERS.load(Relaxed), 15);
        assert!(RETURNS.load(Relaxed) > 0);
        assert_eq!(audit(false), 0);
        assert_eq!(dlclose(dso), 0);
    });
}
