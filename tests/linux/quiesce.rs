extern crate std;

use super::*;
use std::{sync::Mutex, thread};

static SIGNAL_TEST: Mutex<()> = Mutex::new(());

#[test]
fn late_delivery_and_masked_exit() {
    let _guard = SIGNAL_TEST.lock().unwrap();
    // Force an accepted send to remain pending past the release deadline.
    let mut mask = 0;
    unsafe { super::super::mask_signals(&mut mask).unwrap() };
    let (sig, old) = install().unwrap();
    let me = unsafe { syscall(Thread(Tid, [0; 6])) } as usize;
    let pid = unsafe { syscall(Thread(Pid, [0; 6])) } as usize;
    let mut round = Round {
        pid,
        me,
        sig,
        deadline: 0,
        used: 1,
    };
    let slot = &SLOTS[0];
    slot.tid.store(me, Release);
    assert_eq!(round.signal(me, sig), 0);
    assert_eq!(round.release(), Err(abi::EBUSY));
    assert_eq!(slot.tid.load(Acquire), me);
    unsafe { super::super::restore_signals(mask) };
    assert_eq!(slot.tid.load(Acquire), me | LEAVING);

    // Even a completed acknowledgement cannot retire a masked signal frame.
    unsafe { super::super::mask_signals(&mut mask).unwrap() };
    assert_eq!(round.release(), Err(abi::EBUSY));
    unsafe { super::super::restore_signals(mask) };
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
                        syscall(Thread(Yield, [0; 6]));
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
    };
    QUIESCE_LOCK.store(true, Release);
    assert_eq!(round.finish([0; 4], Err(abi::EBUSY)), Err(abi::EIO));
    assert_eq!(round.finish([0; 4], Ok(0)), Ok(abi::EIO));
    // A published patch keeps its RX restoration error even if cleanup fails.
    assert_eq!(round.finish([0; 4], Ok(abi::EACCES)), Ok(abi::EACCES));
    assert_eq!(with_quiesced_threads(0, 1, || Ok(0)), Err(abi::EBUSY));
    QUIESCE_LOCK.store(false, Release);
}
