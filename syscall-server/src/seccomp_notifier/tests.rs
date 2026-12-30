// SPDX-License-Identifier: MIT
use super::*;
use crate::context::tests::{isolated, setrlimit, signal, PROBE};
use core::sync::atomic::AtomicI32;
use std::{
    cell::{Cell, RefCell},
    env, format, fs, thread,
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
pub(super) fn spawn() -> Option<()> {
    WORKERS.with_borrow_mut(|workers| {
        return_if!(CASE.load(Relaxed) == 1 && workers.len() == 1, None);
        workers.push(thread::spawn(|| {
            worker(0);
        }));
        Some(())
    })
}

pub(super) unsafe fn raw(nr: i64, a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64) -> i64 {
    let case = CASE.load(Relaxed);
    let trace = case == 2;
    match (nr, a1) {
        (SYS_PRCTL, _) if case == 0 => -13,
        (SYS_PRCTL, _) => 0,
        (SYS_SECCOMP, _) => {
            let prog = unsafe { &*(a2 as *const Program) };
            let code = unsafe {
                core::slice::from_raw_parts(prog.filter as *const Insn, prog.len as usize)
            };
            // Retry on unsupported flags or a divergent sibling filter.
            if INDEX.replace(1) == 0 {
                assert_eq!((a0, a1), (1, 0x19));
                return_if!(trace, -22);
                return_if!(case == 4, -3);
            } else {
                assert!(trace || case == 4);
                assert_eq!((a0, a1), (1, 8));
            }
            let guard = code.len() - 12;
            assert!(code[..guard]
                .iter()
                .all(|i| !i.off.to_ne_bytes().contains(&CHECK)));
            let fields = |i: &Insn| {
                (
                    u16::from_ne_bytes([i.code, i.regs]),
                    i.off.to_ne_bytes(),
                    i.imm as u32,
                )
            };
            assert_eq!(fields(&code[0]), (0x20, [0, 0], 4));
            let arch = if cfg!(target_arch = "x86_64") {
                0xc000003e
            } else {
                0xc00000b7
            };
            assert_eq!(fields(&code[1]), (0x15, [1, 0], arch));
            for rule in [&code[2], &code[code.len() - 1]] {
                assert_eq!(fields(rule), (6, [0, 0], 0x7fff0000))
            }
            assert!(code.iter().all(|i| i.imm != i32::MIN));
            42
        }
        (SYS_IOCTL, RECV) => {
            let idx = INDEX.replace(INDEX.get() + 1);
            let req = unsafe { &mut *(a2 as *mut Request) };
            req.nr = SYS_OPENAT as i32;
            if trace {
                let &mode = some_or_return!([0, 1, 2, 0o1000, 0o100].get(idx), -9);
                req.id = idx as u64;
                req.pid = bpftime_runtime::linux::tid() as u32;
                let path = c"/sys/kernel/tracing/kprobe_events";
                req.args = [AT_FDCWD as i64, path.as_ptr() as i64, mode, 0, 0, 0];
            } else if idx == 0 {
                req.id = 123;
                req.args[1] = 1; // The failed owner check must prevent a dereference.
            } else {
                return -9;
            }
            0
        }
        (SYS_IOCTL, SEND) => {
            let resp = unsafe { &*(a2 as *const Response) };
            if trace && resp.id == 0 && resp.error == 0 {
                READS.fetch_add(1, Relaxed);
                unsafe { sys::raw(SYS_CLOSE, resp.val, 0, 0, 0, 0, 0) };
            } else if trace && resp.id != 0 && resp.error == -38 {
                WRITES.fetch_add(1, Relaxed);
            } else if resp.id == 123 && resp.flags == 1 {
                CONTINUED.fetch_add(1, Relaxed);
            }
            0
        }
        _ => unsafe { sys::raw(nr, a0, a1, a2, a3, a4, a5) },
    }
}

#[test]
fn dup_without_f_dupfd() {
    crate::context::tests::session(|| {
        let deny = Insn::classic(6, 0, 0, 0x50001); // SECCOMP_RET_ERRNO | EPERM
        let rules = [
            load(0),
            eq(SYS_FCNTL, 0, 3),
            load(24),
            eq(0, 0, 1),
            deny,
            ALLOW,
        ];
        let prog = Program {
            len: rules.len() as u16,
            filter: rules.as_ptr() as u64,
        };
        assert_eq!(unsafe { sys::raw(SYS_PRCTL, 38, 1, 0, 0, 0, 0) }, 0);
        let filter = &raw const prog as i64;
        assert_eq!(unsafe { sys::raw(SYS_SECCOMP, 1, 0, filter, 0, 0, 0) }, 0);
        let args = [2, 0, 0, 0, 0, 0];
        let direct = |nr| unsafe { context::hooks::dispatch(nr, args, 0) };
        assert_eq!(direct(SYS_FCNTL), -1);
        for fd in [direct(SYS_DUP), unsafe { dispatch(SYS_DUP, args, 1) }] {
            assert!(fd >= 0);
            crate::context::tests::release(fd as i32);
        }
    })
}

#[test]
fn installation() {
    let modes = ["denied", "partial", "tracefs", "esrch", "log"];
    isolated(&modes, |mode| unsafe {
        env::set_var("BPFTIME_GO_SECCOMP", "1");
        let path = format!("/tmp/seccomp-log-{}", getpid());
        let case = match mode {
            "denied" => 0,
            "partial" => 1,
            "esrch" => 4,
            "tracefs" => {
                PROBE.store(-1, Relaxed);
                2
            }
            _ => {
                fs::File::create_new(&path).unwrap();
                log_output::setup(path.as_bytes(), 2, false);
                assert!(log_output::ENABLED.load(Acquire));
                signal(25, 1); // SIGXFSZ
                assert_eq!(setrlimit(1, &[0, 0]), 0);
                3
            }
        };
        CASE.store(case, Relaxed);
        LISTENER.store(STARTING, Release);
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
        assert_eq!(LISTENER.load(Acquire), if case < 2 { 1 } else { 45 });
    })
}
