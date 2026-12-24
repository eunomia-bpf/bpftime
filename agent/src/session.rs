// SPDX-License-Identifier: MIT

use super::*;

pub const IDLE: u8 = 0;
const STARTING: u8 = 1;
pub const READY: u8 = 2;
pub const UPDATING: u8 = 3;
const EXITING: u8 = 4;
pub const BUSY: i32 = 1;
pub const INVALID: i32 = -22; // -EINVAL

static STATE: AtomicU8 = AtomicU8::new(IDLE);
static OWNER: AtomicI32 = AtomicI32::new(0);
static UPDATER: AtomicUsize = AtomicUsize::new(0);

fn transition(from: u8, to: u8) -> Result<u8, u8> {
    STATE.compare_exchange(from, to, SeqCst, SeqCst)
}
pub fn state() -> u8 {
    STATE.load(SeqCst)
}

pub fn child(pid: i32) -> bool {
    let owner = OWNER.load(SeqCst);
    owner != 0 && owner != pid
}

// Only the winning loader may publish a context. Exit takes precedence.
pub fn start(pid: i32, init: impl FnOnce() -> bool) -> Result<bool, u8> {
    transition(IDLE, STARTING)?;
    OWNER.store(pid, SeqCst);
    let ok = init();
    if !ok {
        OWNER.store(0, SeqCst);
    }
    let next = if ok { READY } else { IDLE };
    let _ = transition(STARTING, next);
    Ok(ok)
}

pub fn update(tid: usize, apply: impl FnOnce() -> i32) -> i32 {
    if let Err(state) = transition(READY, UPDATING) {
        return if state == UPDATING { BUSY } else { INVALID };
    }
    UPDATER.store(tid, SeqCst);
    let rc = apply();
    UPDATER.store(0, SeqCst);
    let _ = transition(UPDATING, READY);
    rc
}

// Never quiesce under another updater or wait for our own stack.
pub fn exit(tid: usize, mut wait: impl FnMut() -> bool) -> bool {
    loop {
        let current = state();
        return_if!(current == EXITING, false);
        if current == UPDATING && UPDATER.load(SeqCst) != tid {
            return_if!(!wait(), false);
            continue;
        }
        return_if!(transition(current, EXITING).is_ok(), true);
    }
}

// The first force_reinit wins. Apply overrides only after admission.
pub fn options(args: &[u8], apply: bool) -> bool {
    return_if!(apply && !cfg!(feature = "cuda"), false);
    for arg in args.split(|b| matches!(b, b';' | b' ' | b'\t')) {
        if !apply {
            if let Some(v) = arg.strip_prefix(b"force_reinit=") {
                return matches!(v, b"1" | b"true" | b"yes");
            }
        } else if let Some(v) = arg.strip_prefix(b"cuda_late_ptx_dir=") {
            set_override(c"BPFTIME_CUDA_LATE_PTX_DIR", v);
        } else if let Some(v) = arg.strip_prefix(b"cuda_disable_cuobjdump=") {
            set_override(c"BPFTIME_CUDA_DISABLE_CUOBJDUMP", v);
        }
    }
    false
}

#[test]
fn exit_during_update() {
    extern crate std;
    let (ready, started) = std::sync::mpsc::channel();
    let (finish, waiting) = std::sync::mpsc::channel();
    assert_eq!(start(3, || true), Ok(true));
    let worker = std::thread::spawn(move || {
        update(1, || {
            ready.send(()).unwrap();
            waiting.recv().unwrap();
            0
        })
    });
    started.recv().unwrap();
    let mut release = Some(finish);
    assert!(exit(2, || {
        if let Some(tx) = release.take() {
            tx.send(()).unwrap();
        }
        std::thread::yield_now();
        true
    }));
    assert_eq!(worker.join().unwrap(), 0);
    assert_eq!(state(), EXITING);

    STATE.store(IDLE, SeqCst);
    assert_eq!(start(3, || true), Ok(true));
    update(1, || {
        assert!(child(4));
        assert!(!exit(2, || false));
        assert_eq!(update(2, || unreachable!()), BUSY);
        assert!(exit(1, || unreachable!()));
        0
    });
    assert!(!exit(1, || unreachable!()));
}
