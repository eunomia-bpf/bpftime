// SPDX-License-Identifier: MIT
use super::*;
use crate::context::tests::{isolated, setrlimit, signal, PROBE};
use std::{
    cell::{Cell, RefCell},
    env,
    ffi::CString,
    format, fs, thread,
    vec::Vec,
};
std::thread_local! {
    static WORKERS: RefCell<Vec<thread::JoinHandle<()>>> = const { RefCell::new(Vec::new()) };
    static INDEX: Cell<usize> = const { Cell::new(0) };
}
static CASE: AtomicI32 = AtomicI32::new(0);
static CONTINUED: AtomicI32 = AtomicI32::new(0);
static READS: AtomicI32 = AtomicI32::new(0);
static WRITES: AtomicI32 = AtomicI32::new(0);
pub(super) unsafe fn pthread_create(
    _: &mut usize,
    _: Ptr,
    entry: unsafe extern "C" fn(Ptr) -> Ptr,
    arg: Ptr,
) -> i32 {
    WORKERS.with_borrow_mut(|workers| {
        if CASE.load(Relaxed) == 1 && workers.len() == 1 {
            return 11;
        }
        let owner = arg as usize;
        workers.push(thread::spawn(move || {
            entry(owner as Ptr);
        }));
        0
    })
}
pub(super) fn pthread_detach(_: usize) {}
pub(super) extern "C" fn passthrough(
    _: i64,
    _: i64,
    _: i64,
    _: i64,
    _: i64,
    _: i64,
    _: i64,
    _: i64,
    _: i64,
    _: i64,
) -> i64 {
    -38
}

pub(super) unsafe fn raw(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 {
    let trace = CASE.load(Relaxed) == 2;
    match (n, b) {
        (PRCTL, _) => {
            if CASE.load(Relaxed) == 0 {
                -13
            } else {
                0
            }
        }
        (SECCOMP, _) => {
            let p = &*(c as *const Program);
            let code = core::slice::from_raw_parts(p.filter, p.len as usize);
            assert_eq!((a, b), (1, 8));
            assert!(code.len() >= 4);
            assert_eq!((code[0].code, code[0].k), (0x20, 4));
            assert_eq!(
                (code[1].code, code[1].k, code[1].yes),
                (0x15, if X86 { 0xc000003e } else { 0xc00000b7 }, 1)
            );
            for rule in [code[2], code[code.len() - 1]] {
                assert_eq!((rule.code, rule.k), (6, 0x7fff0000))
            }
            assert!(code.iter().all(|i| i.k != 0x80000000));
            42
        }
        (IOCTL, RECV) => {
            let i = INDEX.replace(INDEX.get() + 1);
            let r = &mut *(c as *mut Request);
            r.nr = OPENAT as i32;
            if trace {
                let Some(&mode) = [0, 1, 2, 0o1000, 0o100].get(i) else {
                    return -9;
                };
                r.id = i as u64;
                r.pid = sys::raw(if X86 { 186 } else { 178 }, 0, 0, 0, 0, 0, 0) as u32;
                r.args = [
                    AT_FDCWD,
                    c"/sys/kernel/tracing/kprobe_events".as_ptr() as i64,
                    mode,
                    0,
                    0,
                    0,
                ];
            } else if i == 0 {
                r.id = 123;
                r.args[1] = 1; // The failed owner check must prevent a dereference.
            } else {
                return -9;
            }
            0
        }
        (IOCTL, SEND) => {
            let r = &*(c as *const Response);
            if trace && r.id == 0 && r.error == 0 {
                READS.fetch_add(1, Relaxed);
                sys::raw(CLOSE, r.val, 0, 0, 0, 0, 0);
            } else if trace && r.id != 0 && r.error == -38 {
                WRITES.fetch_add(1, Relaxed);
            } else if r.id == 123 && r.flags == 1 {
                CONTINUED.fetch_add(1, Relaxed);
            }
            0
        }
        _ => sys::raw(n, a, b, c, d, e, f),
    }
}

#[test]
fn installation() {
    isolated(&["denied", "partial", "tracefs", "log"], |mode| unsafe {
        env::set_var("BPFTIME_GO_SECCOMP", "1");
        let path = format!("/tmp/seccomp-log-{}", getpid());
        let case = match mode {
            "denied" => 0,
            "partial" => 1,
            "tracefs" => {
                PROBE.store(-1, Relaxed);
                2
            }
            _ => {
                fs::File::create_new(&path).unwrap();
                log_output::bpftime_log_setup(
                    CString::new(path.as_str()).unwrap().as_ptr(),
                    2,
                    false,
                );
                assert!(log_output::ENABLED.load(Acquire));
                signal(25, 1); // SIGXFSZ
                assert_eq!(setrlimit(1, &[0, 0]), 0);
                3
            }
        };
        CASE.store(case, Relaxed);
        assert_eq!(install(), case >= 2);
        WORKERS.with_borrow_mut(|w| {
            assert_eq!(w.len(), if case == 1 { 1 } else { 4 });
            for t in w.drain(..) {
                t.join().unwrap()
            }
        });
        if case == 2 {
            assert_eq!((READS.load(Relaxed), WRITES.load(Relaxed)), (4, 16));
        }
        if case == 3 {
            assert_eq!(CONTINUED.load(Relaxed), 4);
            log_output::drain(true);
            fs::remove_file(path).unwrap();
            assert!(!log_output::ENABLED.load(Acquire));
        }
        assert_eq!(LISTENER.load(Acquire), if case < 2 { -2 } else { 42 });
    })
}
