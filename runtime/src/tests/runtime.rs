// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use core::sync::atomic::Ordering::Relaxed;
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
        assert_eq!(Ok(bpftime_log_level(true)), expected.parse());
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
                .args(["--exact", "ffi::tests::log_level_precedence"])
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
    let slots = [ShmLock::default(), ShmLock::default()];
    let p = slots.as_ptr();
    // Stable storage until the last lease is returned.
    unsafe {
        for m in &slots {
            assert!(!bpftime_shm_lock_is_ready(m));
            assert!(bpftime_shm_lock_init(m));
        }
        let before = bpftime_shm_lock_trylock_skips();
        let guard = slots[1].try_lock_bounded(0);
        assert!(guard.is_some());
        assert!(bpftime_shm_lock_init(&slots[1]));
        assert_eq!(slots[1].with_lock(false, false, || 7), 7);
        assert_eq!(slots[1].with_lock(true, false, || 7), -crate::sys::EBUSY);
        assert_eq!(bpftime_shm_lock_try_lease_slot(p, 2, 3), 0);
        bpftime_shm_lock_release_slot(p, 2, -1);
        assert_eq!(bpftime_shm_lock_try_lease_slot(p, 2, 1), -1);
        assert_eq!(bpftime_shm_lock_trylock_skips() - before, 2);
        drop(guard);
        assert_eq!(bpftime_shm_lock_try_lease_slot(p, 2, 3), 1);
        for i in 0..2 {
            bpftime_shm_lock_release_slot(p, 2, i);
            let m = &slots[i as usize];
            assert!(m.try_lock_bounded(1).is_some());
            bpftime_shm_lock_destroy(m);
            assert!(!m.ready());
        }
    }
}
#[test]
fn serialized_updates() {
    let lock = ShmLock::default();
    let count = AtomicU32::new(0);
    assert!(unsafe { lock.init() });
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..1000 {
                    assert_eq!(
                        lock.with_lock(true, true, || {
                            count.store(count.load(Relaxed) + 1, Relaxed);
                            0
                        }),
                        0
                    );
                }
            });
        }
    });
    assert_eq!(count.load(Relaxed), 4000);
    unsafe { lock.destroy() }
}
#[test]
fn blocking_timeout_and_reacquire() {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};
    let lock = ShmLock::default();
    assert!(unsafe { lock.init() });
    let (tx, rx) = mpsc::channel();
    std::thread::scope(|scope| {
        let before = bpftime_shm_lock_trylock_skips();
        let held = lock.acquire(true);
        assert!(held.is_ok());
        scope.spawn(|| {
            let start = Instant::now();
            let missed = lock.acquire(true).is_err();
            let _ = tx.send((missed, start.elapsed()));
        });
        // Release even if a regression leaves the waiter blocked.
        let result = rx.recv_timeout(Duration::from_secs(2));
        drop(held);
        assert!(bpftime_shm_lock_trylock_skips() > before);
        assert!(matches!(result, Ok((true, elapsed)) if elapsed >= Duration::from_millis(90)));
    });
    assert!(lock.acquire(true).is_ok());
    unsafe { lock.destroy() }
}

#[test]
fn drain_wrapped_perf_record() {
    let mut ring = [0u8; 64];
    let mut out = [0u8; 64];
    let (mut head, mut tail, mut len) = (61u64, 61u64, 0usize);
    let data = [1, 2, 3];
    unsafe {
        let hp = &raw mut head;
        let tp = &raw mut tail;
        let base = ring.as_mut_ptr();
        let dst = out.as_mut_ptr();
        let drain = move |cap, n: &mut usize| drain_record(base, 64, hp, tp, dst, cap, n);
        assert_eq!(drain(64, &mut len), 0);
        assert_eq!(
            perf_append(hp, tp, base, 64, perf::sample, data.as_ptr(), 3),
            0
        );
        assert_eq!(drain(8, &mut len), -28);
        assert_eq!((len, tail), (16, 61));
        assert_eq!(drain(64, &mut len), 1);
        assert_eq!(&out[8..12], &4u32.to_ne_bytes());
        assert_eq!(&out[12..15], &data);
        assert_eq!(drain(64, &mut len), 0);
        *hp = tail + 65;
        assert_eq!(drain(64, &mut len), -5);
        assert_eq!(head, tail);
        assert_eq!(bpftime_perf_event_drain(-1, null_mut(), 1, &mut len), -22);
    }
}

#[test]
fn perf_event_admission() {
    let mut enabled = false;
    let set = perf_set_enabled;
    unsafe {
        assert_eq!(set(core::ptr::null_mut(), true), -sys::EINVAL as i32);
        for value in [true, false] {
            assert_eq!(set(&mut enabled, value), 0);
            assert_eq!(enabled, value);
        }
    }
    assert_eq!(shm::perf::admit(usize::MAX, 0), -sys::E2BIG as i32);
}
#[test]
fn split_sample_preserves_slack_and_wraps_the_raw_size() {
    let mut data = [0u8; 32];
    let (mut head, tail) = (24, 24);
    let buf = [1, 2, 3, 4];
    let base = data.as_mut_ptr();
    let mut append =
        || unsafe { perf_append(&mut head, &tail, base, 32, perf::sample, buf.as_ptr(), 4) };
    assert_eq!(append(), 0);
    assert_eq!(append(), -sys::ENOSPC as i32);
    assert_eq!(head, 40);
    assert_eq!(data[24..28], perf::PERF_RECORD_SAMPLE.to_ne_bytes());
    assert_eq!(data[..4], 4u32.to_ne_bytes());
    assert_eq!(data[4..8], buf);

    // A full ring keeps both the pending loss and the new drop.
    let mut lost = 1;
    let rc = unsafe {
        perf_ring_output(
            ((&raw mut head).cast(), (&raw const tail).cast()),
            base,
            32,
            &mut lost,
            true,
            buf.as_ptr(),
            4,
        )
    };
    assert_eq!((rc, lost, head), (0, 2, 40));
}

#[test]
fn missing_storage_fails_before_access() {
    use core::ptr::{null, null_mut};
    unsafe {
        assert!(!bpftime_rs_pid_update(null(), 1, 1, true));
        assert_eq!(handler_manager::next_live(&[], 0), -1);
        assert!(bpftime_rs_hash_lookup_ptr(null_mut(), &1, null_mut(), 0).is_null());
        assert_eq!(queue::push(null_mut(), &1, 0), -sys::EINVAL);
        assert!(stack_trace::valid(None).is_none());
        assert_eq!(probe_read_str(null_mut(), 1, &0), -sys::EINVAL);
    }
}

#[test]
fn attach_scan_skips_reserved_slots() {
    use handler_manager::*;
    let slots = &[0, 0, 2, 2].map(AtomicU32::new);
    let ticket = prepare(slots, 1, false);
    assert!(finish(slots, 1, ticket, true) && installed(slots, 1));
    for (start, expected) in [(usize::MAX, -1), (0, 2), (3, 3), (4, -1)] {
        assert_eq!(next_live(slots, start), expected);
    }
    assert!(publish(slots, 1, ticket));
    assert_eq!(next_live(slots, 0), 1);
}

#[test]
fn reset_invalidates_unpublished_ticket() {
    use handler_manager::*;
    let slots = &[const { AtomicU32::new(0) }; 128];
    let reserve = || {
        let t = prepare(slots, 3, false);
        assert_ne!(t, 0);
        assert!(finish(slots, 3, t, true) && installed(slots, 3));
        t
    };
    let old = reserve();
    assert!(!is_free(slots, 3));
    assert_eq!(is_allocated(slots, 3), 0);
    assert!(claim_reset(slots, 3));
    clear(slots, 3);
    assert!(is_free(slots, 3));
    let next = reserve();
    assert!(!publish(slots, 3, old));
    assert!(publish(slots, 3, next));
    assert!(claim_reset(slots, 3));
    clear(slots, 3);
}

#[test]
fn array_key_and_cpu_bounds_preserve_errno() {
    let data = &mut [0u64; 4];
    let d = data.as_mut_ptr().cast();
    let v = (&99u64 as *const u64).cast();
    let key = |k: &u32| core::ptr::from_ref(k).cast();
    let mut err = 123;
    let mut p = MapPlan {
        array_kind: 4,
        size: 4,
        entries: 2,
        ..Default::default()
    };
    unsafe {
        let before = host_errno();
        assert!(array_lookup(&p, d, key(&2), 0, &mut err).is_null());
        assert_eq!(err, 123);
        for kind in [3, 4] {
            p.array_kind = kind;
            for cpu in [-1, 0] {
                assert!(array_lookup(&p, null_mut(), key(&0), cpu, &mut err).is_null());
            }
        }
        p.array_kind = 1;
        p.size = 8;
        p.entries = 4;
        assert!(array_lookup(&p, d, key(&0), -1, &mut err).is_null());
        assert!(array_lookup(&p, d, key(&0), 0, &mut err).is_null());
        assert_eq!(err, -EINVAL as i32);
        assert_eq!(array_update(&p, d, key(&0), v, 0, 0), -EINVAL);
        p.ncpu = 1;
        p.slots = 1;
        assert_eq!(
            array_update(&p, d, core::ptr::null(), v, 0, 0),
            -sys::ENOENT
        );
        assert_eq!(array_update(&p, d, core::ptr::null(), v, 3, 0), -EINVAL);
        assert_eq!(host_errno(), before);
    }
}

// The child reset releases every task image, so isolate it from parallel tests.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn after_fork_preserves_callback_scope() -> std::io::Result<()> {
    use std::{env, process::Command};
    if env::var_os("BPFTIME_TEST_FORK_RESET").is_none() {
        assert!(Command::new(env::current_exe()?)
            .args(["--exact", "ffi::tests::after_fork_preserves_callback_scope"])
            .env("BPFTIME_TEST_FORK_RESET", "1")
            .status()?
            .success());
        return Ok(());
    }
    unsafe {
        sys::task::init();
        assert_ne!(sys::task::current(), 0);
        let t = sys::helpers::local();
        (*t).helper.host = 42;
        (*t).callbacks.depth = 1;
        (*t).callbacks.suppressed = true;
        (*t).execution.cpu.set(7);
        sys::task::after_fork();
        assert_eq!((*t).helper.host, 0);
        assert!((*t).task.load(Relaxed).is_null());
        assert_eq!((*t).callbacks.depth, 1);
        assert!((*t).callbacks.suppressed);
        assert_eq!((*t).execution.cpu.get(), 7);
    }
    Ok(())
}

// Exercise late initialization in a fresh process, before any task key exists.
#[cfg(target_env = "gnu")]
#[test]
fn callbacks_with_high_pthread_key() -> std::io::Result<()> {
    use std::{env, process::Command};
    if env::var_os("BPFTIME_TEST_LATE_INIT").is_none() {
        assert!(Command::new(env::current_exe()?)
            .args(["--exact", "ffi::tests::callbacks_with_high_pthread_key"])
            .env("BPFTIME_TEST_LATE_INIT", "1")
            .status()?
            .success());
        return Ok(());
    }
    unsafe extern "C" fn unused(_: *mut u8) {}
    extern "C" {
        fn pthread_key_create(key: *mut u32, release: unsafe extern "C" fn(*mut u8)) -> i32;
        fn pthread_key_delete(key: u32) -> i32;
    }
    unsafe {
        let mut keys = [0; 40];
        for key in &mut keys {
            assert_eq!(pthread_key_create(key, unused), 0);
        }
        sys::task::init();
        for key in keys {
            assert_eq!(pthread_key_delete(key), 0);
        }
        assert_eq!(sys::task::current(), 0);
        check_thread_state(1, &std::sync::Barrier::new(1));
    }
    Ok(())
}

unsafe fn check_thread_state(id: i32, ready: &std::sync::Barrier) {
    let c = sys::task::bpftime_callback_state();
    let slot = scratch();
    if !slot.is_null() {
        slot.write(id);
    }
    ready.wait();
    assert!(!slot.is_null());
    assert!(!c.is_null());
    assert_eq!((*c).depth, 0);
    (*c).depth = 1;
    assert!(callback_active());
    assert!(bpftime_enter_bpf_exec(false));
    bpftime_vcpu_override_enter(id, null_mut(), null_mut());
    assert_eq!(my_sched_getcpu(), id);
    assert_eq!(scratch(), slot);
    assert_eq!(*slot, id);
    bpftime_leave_bpf_exec();
    (*c).depth = 0;
}

#[test]
fn callbacks_survive_task_pool_exhaustion_and_recycling() {
    unsafe { sys::task::init() };
    let task = || unsafe { sys::task::current() };
    if !sys::task::SUPPORTED {
        assert_eq!(task(), 0);
        return;
    }
    let here = task();
    assert_ne!(here, 0);
    // Hold every task image concurrently. Even a cache miss must admit probes.
    let ready = &std::sync::Barrier::new(96);
    std::thread::scope(|scope| {
        for id in 1..=96 {
            scope.spawn(move || unsafe {
                let image = task();
                check_thread_state(id, ready);
                if image != 0 {
                    assert_eq!(task(), image);
                }
            });
        }
    });
    // More successive workers than the entire pool, with the parent slot held.
    for _ in 0..70 {
        std::thread::scope(|s| {
            assert!(s
                .spawn(|| {
                    let p = task();
                    assert_ne!(p, 0);
                    assert_ne!(p, here);
                    assert_eq!(task(), p);
                })
                .join()
                .is_ok());
        });
    }
    assert_eq!(task(), here);
}
