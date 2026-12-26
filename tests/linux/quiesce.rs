extern crate std;

use super::*;
use std::{sync::Mutex, thread};

static SIGNAL_TEST: Mutex<()> = Mutex::new(());

#[test]
fn late_delivery_and_masked_exit() {
    let _guard = SIGNAL_TEST.lock().unwrap();
    // Force an accepted send to remain pending past the release deadline.
    let mut mask = 0;
    unsafe { mask_signals(&mut mask).unwrap() };
    let (sig, old) = install(64).unwrap();
    let me = unsafe { sys(Tid, [0; 6]) } as usize;
    let pid = unsafe { sys(Pid, [0; 6]) } as usize;
    let mut round = Round {
        pid,
        me,
        sig,
        deadline: 0,
        used: 1,
        masked: false,
    };
    let slot = &SLOTS[0];
    slot.0.store(me, Release);
    assert_eq!(round.signal(me, sig), 0);
    assert_eq!(round.release(), Err(abi::EBUSY));
    assert_eq!(slot.0.load(Acquire), me);
    unsafe { restore_signals(mask) };
    assert_eq!(slot.0.load(Acquire), me | LEAVING);

    // Even a completed acknowledgement cannot retire a masked signal frame.
    unsafe { mask_signals(&mut mask).unwrap() };
    assert_eq!(round.release(), Err(abi::EBUSY));
    unsafe { restore_signals(mask) };
    round.release().unwrap();
    action(sig, Some(&old)).unwrap();
}

#[test]
fn publish_during_thread_churn() {
    let _guard = SIGNAL_TEST.lock().unwrap();
    let old = action(64, None).unwrap();

    // Keep a survivor executing while a second thread creates and joins
    // siblings. Every successful publication must stop both counters.
    let stop = AtomicBool::new(false);
    let ticks = AtomicUsize::new(0);
    let births = AtomicUsize::new(0);
    thread::scope(|scope| {
        scope.spawn(|| {
            while !stop.load(Acquire) {
                ticks.fetch_add(1, SeqCst);
            }
        });
        scope.spawn(|| {
            while !stop.load(Acquire) {
                thread::scope(|s| {
                    s.spawn(|| {
                        births.fetch_add(1, SeqCst);
                        thread::sleep(std::time::Duration::from_micros(300));
                    });
                });
                thread::yield_now();
            }
        });
        while ticks.load(SeqCst) == 0 || births.load(SeqCst) < 2 {
            thread::yield_now();
        }
        let mut commits = 0;
        let mut failure = None;
        for _ in 0..128 {
            let mut moved = false;
            let result = unsafe {
                crate::with_signal_guard(true, || {
                    with_quiesced_threads(0, 1, || {
                        let snapshot = || (ticks.load(SeqCst), births.load(SeqCst));
                        let before = snapshot();
                        sys(Yield, [0; 6]);
                        moved = snapshot() != before;
                        Ok(0)
                    })
                })
            };
            match result {
                Ok(0) if !moved => commits += 1,
                Err(abi::EBUSY) => (),
                other => {
                    failure = Some(other);
                    break;
                }
            }
        }
        stop.store(true, Release);
        assert_eq!(failure, None);
        assert!(commits > 0);
        assert!(births.load(SeqCst) > 2);
    });
    assert_eq!(action(64, None).unwrap(), old);
}

#[test]
fn failed_restoration_poison_preserves_publication() {
    let _guard = SIGNAL_TEST.lock().unwrap();
    // Signal zero makes every rt_sigaction attempt fail without touching
    // the test process's real dispositions.
    let mut round = Round {
        pid: 0,
        me: 0,
        sig: 0,
        deadline: 0,
        used: 0,
        masked: false,
    };
    QUIESCE_LOCK.store(true, Release);
    assert_eq!(round.finish([0; 4], Err(abi::EBUSY), false), Err(abi::EIO));
    assert_eq!(round.finish([0; 4], Ok(0), false), Ok(abi::EIO));
    // A published patch keeps its RX restoration error even if cleanup fails.
    assert_eq!(
        round.finish([0; 4], Ok(abi::EACCES), false),
        Ok(abi::EACCES)
    );
    assert_eq!(with_quiesced_threads(0, 1, || Ok(0)), Err(abi::EBUSY));
    QUIESCE_LOCK.store(false, Release);
}

#[test]
fn masked_signal_falls_back_to_lower_rt_signal() {
    let _guard = SIGNAL_TEST.lock().unwrap();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (stop_tx, stop_rx) = std::sync::mpsc::channel();
    let h = thread::spawn(move || {
        let bit = 1u64 << (64 - 1);
        let mut old = 0u64;
        let args = abi::signal_args(
            abi::SIG_BLOCK,
            &bit as *const u64 as usize,
            &mut old as *mut u64 as usize,
        );
        assert_eq!(unsafe { sys(Mask, args) }, 0);
        ready_tx.send(()).unwrap();
        let _ = stop_rx.recv();
        unsafe { restore_signals(old) };
    });
    ready_rx.recv().unwrap();
    let res = crate::with_signal_guard(true, || with_quiesced_threads(0, 1, || Ok(7)));
    let _ = stop_tx.send(());
    h.join().unwrap();
    assert_eq!(res, Ok(7));
    assert!(!QUIESCE_LOCK.load(Acquire));
}

#[test]
fn release_is_idempotent_on_retired_slots_and_transient_mask_retries() {
    let _guard = SIGNAL_TEST.lock().unwrap();
    let pid = unsafe { sys(Pid, [0; 6]) } as usize;
    let me = unsafe { sys(Tid, [0; 6]) } as usize;
    let mut round = Round {
        pid,
        me,
        sig: 64,
        deadline: now().unwrap().saturating_add(90_000_000),
        used: 2,
        masked: false,
    };
    SLOTS[0].0.store(0, Relaxed);
    SLOTS[1].0.store(0, Relaxed);
    let t0 = now().unwrap();
    assert_eq!(round.release(), Ok(()));
    assert!(now().unwrap().saturating_sub(t0) < 50_000_000);
    assert_eq!(round.used, 0);

    // On the lowest RT signal (37, no lower SIG_DFL fallback), settle() must drain
    // (setting WAKE = 1), yield, and retry rather than failing on attempt 0.
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (stop_tx, stop_rx) = std::sync::mpsc::channel();
    let worker = thread::spawn(move || {
        let bit = 1u64 << (37 - 1);
        let mut old = 0u64;
        let args = abi::signal_args(
            abi::SIG_BLOCK,
            &bit as *const u64 as usize,
            &mut old as *mut u64 as usize,
        );
        assert_eq!(unsafe { sys(Mask, args) }, 0);
        WAKE.store(0, Release);
        ready_tx.send(()).unwrap();
        let wait_until = now().unwrap().saturating_add(50_000_000);
        while WAKE.load(Acquire) == 0 && now().unwrap() < wait_until {
            thread::yield_now();
        }
        unsafe { restore_signals(old) };
        let _ = stop_rx.recv();
    });
    ready_rx.recv().unwrap();
    let res = crate::with_signal_guard(true, || {
        let (sig, old) = install(37)?;
        assert_eq!(sig, 37);
        QUIESCE_LOCK.store(true, Release);
        let mut r = Round {
            pid,
            me,
            sig,
            deadline: now()?.saturating_add(90_000_000),
            used: 0,
            masked: false,
        };
        let mut commit = Some(|| Ok(9));
        let out = r.settle(0, 1, &mut commit);
        r.finish(old, out, false)
    });
    let _ = stop_tx.send(());
    worker.join().unwrap();
    assert_eq!(res, Ok(9));
    assert!(!QUIESCE_LOCK.load(Acquire));
}

unsafe fn mask_signals(old: &mut u64) -> crate::Result<()> {
    let rc =
        unsafe { crate::os::sigmask(abi::SIG_BLOCK, &abi::ALL_SIGNALS, old as *mut u64 as usize) };
    (rc >= 0).then_some(()).ok_or(rc)
}

unsafe fn restore_signals(old: u64) {
    let _ = unsafe { crate::os::sigmask(abi::SIG_SETMASK, &old, 0) };
}
