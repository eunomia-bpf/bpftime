// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
extern crate std;
use super::*;
use crate::{
    map::{dispatch, hash, perf},
    shm::{
        handler_manager,
        lock::{self, ShmLock},
    },
    sys::{self, EINVAL},
};
use core::sync::atomic::Ordering::Relaxed;
use core::sync::atomic::{AtomicU32, AtomicU64};
// Use the current test name so the subprocess cannot silently select zero cases after a rename.
pub(crate) fn reexec() -> Option<std::process::Command> {
    use std::{env, process::Command, thread};
    let thread = thread::current();
    let case = thread.name().unwrap_or_else(|| panic!("unnamed case"));
    return_if!(env::var("BPFTIME_TEST_CHILD").as_deref() == Ok(case), None);
    let mut cmd = Command::new(env::current_exe().unwrap_or_else(|e| panic!("{e}")));
    cmd.args(["--exact", case, "--nocapture"])
        .env("BPFTIME_TEST_CHILD", case);
    Some(cmd)
}
pub(crate) fn parallel(n: u32, work: impl Fn(u32) + Sync) {
    let start = std::sync::Barrier::new(n as usize);
    std::thread::scope(|s| {
        for i in 0..n {
            let (work, start) = (&work, &start);
            s.spawn(move || {
                start.wait();
                work(i);
            });
        }
    });
}

pub(crate) fn attr(ty: i32, key_size: u32, value_size: u32, max_ents: u32) -> MapAttr {
    MapAttr {
        ty,
        key_size,
        value_size,
        max_ents,
        flags: (ty == dispatch::LPM_TRIE) as u64,
        ..MapAttr::default()
    }
}
#[test]
fn log_levels() {
    for (spec, expected) in [
        (" trace ", 0),
        ("Debug", 1),
        ("info", 2),
        ("warn", 3),
        (" WARNING ", 3),
        ("err", 4),
        ("error", 4),
        ("Critical", 5),
        ("OFF", 6),
        ("stderr=debug", 1),
        ("info, stderr=ERROR", 4),
        (" STDERR = err , debug", 4),
        ("other=off, warn", 3),
        ("stderr=unknown", 2),
    ] {
        assert_eq!(logger::level(spec.as_bytes(), true), expected, "{spec}");
    }
    assert_eq!(logger::level(b"stderr=off,bpftime_logger=trace", false), 0);
}

#[test]
fn log_level_precedence() -> std::io::Result<()> {
    use std::{env, process::Command};
    if let Ok(expected) = env::var("BPFTIME_TEST_LOG_LEVEL") {
        assert_eq!(Ok(log_level(true)), expected.parse());
        return Ok(());
    }
    // Isolate the environment from parallel tests.
    let spd = "SPDLOG_LEVEL";
    let fallback = "BPFTIME_LOG_LEVEL";
    for (vars, expected) in [
        (&[(fallback, "OFF")][..], "6"),
        (&[(spd, "trace")], "0"),
        (&[(spd, "warn"), (fallback, "INFO")], "3"),
        (&[(spd, ""), (fallback, "DEBUG")], "1"),
    ] {
        assert!(
            Command::new(env::current_exe()?)
                .args(["--exact", "tests::log_level_precedence"])
                .env_remove(spd)
                .env_remove(fallback)
                .envs(vars.iter().copied())
                .env("BPFTIME_TEST_LOG_LEVEL", expected)
                .status()?
                .success(),
            "{vars:?}"
        );
    }
    Ok(())
}

#[test]
fn bounded_reentry_and_slot_exhaustion() {
    // Other contended locks also increment the process-wide skip count.
    if let Some(mut cmd) = reexec() {
        assert!(cmd.status().is_ok_and(|s| s.success()));
        return;
    }
    let slots = [ShmLock::default(), ShmLock::default()];
    // Stable storage until the last lease is returned.
    for m in &slots {
        assert!(!m.ready());
        assert!(unsafe { m.init() });
    }
    let before = bpftime_shm_lock_trylock_skips();
    let guard = slots[1].acquire_with_retries(0);
    assert!(guard.is_ok());
    assert!(unsafe { slots[1].init() });
    assert_eq!(slots[1].with_lock(false, || 7), 7);
    assert_eq!(slots[1].with_lock(true, || 7), -crate::sys::EBUSY);
    assert_eq!(lock::try_lease_slot(&slots, 3), 0);
    assert_eq!(lock::try_lease_slot(&slots, 1), -1);
    assert_eq!(bpftime_shm_lock_trylock_skips() - before, 2);
    drop(guard);
    assert_eq!(lock::try_lease_slot(&slots, 3), 1);
    for m in &slots {
        unsafe { m.release() };
        assert!(m.acquire_with_retries(1).is_ok());
        unsafe { m.destroy() };
        assert!(!m.ready());
    }
}
pub(crate) fn retry_busy(mut op: impl FnMut() -> i64) {
    use std::time::{Duration, Instant};

    let mut rc = op();
    // A preempted lock holder can outlast a fixed number of yields.
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut yields = 0;
    while rc == -crate::sys::EBUSY && Instant::now() < deadline {
        if yields < 64 {
            std::thread::yield_now();
            yields += 1;
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
        rc = op();
    }
    assert_eq!(rc, 0);
}
// The child inherits the parent's contended word, but none of its waiters.
#[test]
fn inherited_owner_is_replaced_once() {
    let word = AtomicU32::new(17 | (1 << 31));
    let count = AtomicU32::new(0);
    parallel(4, |_| {
        let _guard = lock(&word, 23);
        let before = count.load(Relaxed);
        std::thread::yield_now();
        count.store(before + 1, Relaxed);
    });
    assert_eq!(count.load(Relaxed), 4);
    assert_eq!(word.load(Relaxed), 0);
}
#[test]
fn serialized_updates() {
    let lock = ShmLock::default();
    let count = AtomicU32::new(0);
    assert!(unsafe { lock.init() });
    parallel(4, |_| {
        let increment = || {
            count.store(count.load(Relaxed) + 1, Relaxed);
            0
        };
        for _ in 0..1000 {
            retry_busy(|| lock.with_lock(true, increment));
        }
    });
    assert_eq!(count.load(Relaxed), 4000);
    unsafe { lock.destroy() }
}
#[test]
fn bounded_retries_and_reacquire() {
    use std::{sync::mpsc, time::Duration};
    let lock = ShmLock::default();
    assert!(unsafe { lock.init() });
    let (tx, rx) = mpsc::channel();
    std::thread::scope(|scope| {
        let held = lock.acquire();
        assert!(held.is_ok());
        scope.spawn(|| {
            let before = bpftime_shm_lock_trylock_skips();
            let busy = Some(-crate::sys::EBUSY as i32);
            assert_eq!(lock.acquire().err(), busy);
            assert_eq!(lock.acquire_with_retries(0).err(), busy);
            assert_eq!(lock.acquire_with_retries(u8::MAX).err(), busy);
            let _ = tx.send(bpftime_shm_lock_trylock_skips() - before);
        });
        let skips = rx.recv_timeout(Duration::from_millis(100));
        drop(held);
        assert!(matches!(skips, Ok(3..)));
    });
    assert!(lock.acquire().is_ok());
    assert!(lock.acquire_with_retries(1).is_ok());
    unsafe { lock.destroy() }
}

#[test]
fn perf_event_admission() {
    let enabled = core::sync::atomic::AtomicBool::new(false);
    assert_eq!(perf_set_enabled(None, true), -sys::EINVAL as i32);
    for value in [true, false] {
        assert_eq!(perf_set_enabled(Some(&enabled), value), 0);
        assert_eq!(enabled.load(Relaxed), value);
    }
    assert_eq!(
        shm::perf::admit(usize::MAX, None::<()>),
        Err(-sys::E2BIG as i32)
    );
}
#[test]
fn split_sample_preserves_slack_and_wraps_the_raw_size() {
    let mut data = [0u8; 32];
    let (head, tail) = (AtomicU64::new(24), AtomicU64::new(24));
    let buf = [1, 2, 3, 4];
    let base = data.as_mut_ptr();
    let ring = PerfRing {
        head: &head,
        tail: &tail,
        base,
        capacity: 32,
    };
    let append = || unsafe { ring.append(perf::sample, buf.as_ptr(), 4) };
    assert_eq!(append(), 0);
    assert_eq!(append(), -sys::ENOSPC as i32);
    assert_eq!(head.load(Relaxed), 40);
    assert_eq!(data[24..28], perf::PERF_RECORD_SAMPLE.to_ne_bytes());
    assert_eq!(data[..4], 4u32.to_ne_bytes());
    assert_eq!(data[4..8], buf);

    // A full ring keeps both the pending loss and the new drop.
    let lost = AtomicU64::new(1);
    let rc = unsafe { ring.output(&lost, buf.as_ptr(), 4) };
    assert_eq!((rc, lost.into_inner(), head.load(Relaxed)), (0, 2, 40));
}

#[test]
fn missing_storage_fails_before_access() {
    use core::ptr::null_mut;
    unsafe {
        assert_eq!(bpftime_rs_prog_unload(null_mut(), false), INVALID);
        assert_eq!(
            bpftime_rs_load(null_mut(), false, core::ptr::null()),
            INVALID
        );
        assert!(!update_pid(&[], 1, true));
        assert_eq!(handler_manager::next_live(&[], 0), -1);
        assert!(hash::lookup(
            sys::View::from_region(null_mut(), 0, 0),
            &1,
            null_mut(),
            false
        )
        .is_null());
        let empty = Slab::default();
        let empty = sys::View::<Slab>::from_region(
            (&raw const empty).cast_mut().cast(),
            size_of::<Slab>(),
            0,
        )
        .unwrap_or_else(|| unreachable!());
        let rc = empty.queue(&mut 1u8, 5, 0);
        assert_eq!(rc, Err(-sys::EINVAL));
        assert!(stack_map(-1).is_none());
        let err = if option_env!("BPFTIME_CHECK_READ") == Some("0") {
            sys::EINVAL
        } else {
            sys::EFAULT
        };
        assert_eq!(bpf_probe_read_str(0, 1, c"".as_ptr() as u64, 0, 0), -err);
    }
}

#[test]
fn attach_scan_skips_reserved_slots() {
    use handler_manager::*;
    let slots = &[0, 0, 2, 2].map(AtomicU64::new);
    let ticket = prepare(&slots[1], false);
    assert!(finish(&slots[1], ticket, true) && installed(&slots[1]));
    for (start, expected) in [(usize::MAX, -1), (0, 2), (3, 3), (4, -1)] {
        assert_eq!(next_live(slots, start), expected);
    }
    assert!(publish(&slots[1], ticket));
    assert_eq!(next_live(slots, 0), 1);
}

#[test]
fn reset_invalidates_unpublished_ticket() {
    use handler_manager::*;
    let slots = &[const { AtomicU64::new(0) }; 128];
    let reserve = || {
        let t = prepare(&slots[3], false);
        assert_ne!(t, 0);
        assert!(finish(&slots[3], t, true) && installed(&slots[3]));
        t
    };
    let old = reserve();
    assert!(!is_free(&slots[3]));
    assert_eq!(live(slots, 3), 0);
    assert!(claim_reset(&slots[3]));
    clear(&slots[3]);
    assert!(is_free(&slots[3]));
    let next = reserve();
    assert!(!publish(&slots[3], old));
    assert!(publish(&slots[3], next));
    assert!(claim_reset(&slots[3]));
    clear(&slots[3]);
}

#[test]
fn array_key_and_cpu_bounds_preserve_errno() {
    let data = &mut [0u64; 4];
    let d = unsafe { sys::ShmSlice::new(data.as_mut_ptr().cast(), 32) };
    let v = (&99u64 as *const u64).cast();
    let key = |k: &u32| core::ptr::from_ref(k).cast();
    let mut err = 123;
    let mut p = MapPlan {
        ty: dispatch::ARRAY_OF_MAPS,
        size: 4,
        entries: 2,
        ..Default::default()
    };
    unsafe {
        let before = host_errno();
        assert!(p.array_lookup(d, key(&2), 0, &mut err).is_null());
        assert_eq!(err, 123);
        for kind in [dispatch::PROG_ARRAY, dispatch::ARRAY_OF_MAPS] {
            p.ty = kind;
            for cpu in [-1, 0] {
                let empty = Default::default();
                assert!(p.array_lookup(empty, key(&0), cpu, &mut err).is_null());
            }
        }
        p.ty = dispatch::PERCPU_ARRAY;
        p.size = 8;
        p.entries = 4;
        err = 123;
        assert!(p.array_lookup(d, key(&0), -1, &mut err).is_null());
        assert_eq!(err, 123);
        assert!(p.array_lookup(d, key(&0), 0, &mut err).is_null());
        assert_eq!(err, -EINVAL as i32);
        assert_eq!(p.update(d, key(&0), v, 0, false), -EINVAL);
        p.ncpu = 1;
        p.slots = 1;
        assert_eq!(p.update(d, core::ptr::null(), v, 0, false), -sys::ENOENT);
        assert_eq!(p.update(d, core::ptr::null(), v, 3, false), -EINVAL);
        assert_eq!(host_errno(), before);
    }
}
