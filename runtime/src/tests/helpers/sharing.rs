// SPDX-License-Identifier: MIT
use super::*;
use std::collections::BTreeSet;

fn snapshot(slots: &[AtomicI32]) -> BTreeSet<i32> {
    slots
        .iter()
        .map(|s| s.load(SeqCst))
        .filter(|p| *p > 0)
        .collect()
}

fn with_links(test: impl FnOnce(Ptr, &Points<i32>)) {
    shared(|| unsafe {
        extern "C" fn parse(_: Ptr, _: Name, _: *mut Ptr) -> i32 {
            0
        }
        extern "C" fn free(_: Ptr) {}
        extern "C" fn attach(_: Ptr, _: Run, _: Ptr, _: Ptr, ty: i32) -> i32 {
            ty
        }
        extern "C" fn detach(_: Ptr, ty: i32) -> i32 {
            // Close the earlier link after refresh has already visited it.
            if ty == 9 {
                bpftime_close(7);
            }
            0
        }
        let ctx = create_context();
        let ops = Ops {
            parse: Some(parse),
            free: Some(free),
            attach: Some(attach),
            detach: Some(detach),
            ..Ops::default()
        };
        assert_eq!(ops.register(ctx, &[8, 9], null_mut()), 0);
        let code = [0xb7u64, 0x95];
        assert_eq!(
            bpftime_progs_create(4, code.as_ptr().cast(), 2, c"test".as_ptr(), 2),
            4
        );
        for fd in [5, 6] {
            assert_eq!(custom_event(fd, fd + 3, c"test"), fd);
            assert_eq!(attach_link(fd + 2, fd, 4, None, 0), fd + 2);
        }
        let points = backend(8).unwrap().points.as_ref().unwrap();
        assert_eq!(ctx_run(ctx, 0, -1), 0);
        assert_eq!(points.link_count(), 2);
        test(ctx, points);
        assert_eq!(close_context(ctx), 0);
    });
}

fixture!(
    with_links,
    close_during_refresh_detaches_both_links,
    |ctx, points| unsafe {
        bpftime_close(8);
        assert_eq!(ctx_run(ctx, 0, -1), 0);
        assert_eq!(ctx_run(ctx, 0, -1), 0);
        assert_eq!(points.link_count(), 0);
    }
);

fixture!(
    with_links,
    busy_destroy_preserves_tail_target_and_detach_retry,
    |ctx, points| {
        // Link 7 detaches first. Keep link 8 active through both reset paths.
        let target = points.targets().find(|p| p.key.1 == 9).unwrap();
        target.calls.with_lease(|| {
            assert_eq!(ctx_run(ctx, 5, -1), -EBUSY as i32);
            assert_eq!(close_context(ctx), -EBUSY as i32);
            assert_eq!(attached_program(4, |p| p.fd), Some(4));
        });
        assert_eq!(ctx_run(ctx, 3, 8), 0);
    }
);

fixture!(shared, reused_descriptor_and_abandoned_install, || unsafe {
    let slots = segment::table();
    let open = || probe_event(7, 1, core::ptr::null(), 1, 2, 0);
    assert_eq!(open(), 7);
    let old = fd_ticket(7);
    let bindings = [(7, old); 3];
    assert!(valid(&bindings));
    bpftime_close(7);
    assert!(!valid(&bindings));
    assert_eq!(open(), 7);
    assert!(!valid(&bindings));
    child(|| handler_manager::claim_live(&slots[7]));
    bpftime_epoch(true);
    assert_eq!(open(), 7);
});

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fixture!(
    isolated,
    queued_frame_expires_and_replay_keeps_sample,
    || unsafe {
        env::set_var("BPFTIME_ASYNC_EXEC", "*:1");
        bpftime_initialize_global_shm(0);
        bpftime_remove_global_shm();
        let mut p: ProgState = core::mem::zeroed();
        let mut code = 0x95u64;
        let ctx = &raw mut code;
        p.fd = bpftime_progs_create(7, ctx.cast(), 1, c"tail".as_ptr(), 2);
        assert_eq!(p.fd, 7);
        p.ticket = fd_ticket(7);
        p.name = c"tail".as_ptr();
        let exec = execution_tls().unwrap();
        assert!(exec.enter(true));
        let enqueue = || crate::prog::tail::offload(&p, ctx.cast(), 8, Some(1), 4);
        assert!(enqueue());
        let frame = &ring_slot(bpftime_async_ring(), exec.slot.get())
            .as_ref()
            .unwrap()
            .frame;
        assert_eq!(frame.target_ticket, p.ticket);
        exec.leave();
        assert_eq!(frame.ready.load(Acquire), 1);
        let sample = PerfSample {
            pid: 42,
            tid: 77,
            has_cookie: true,
            attach_cookie: 123,
            ..Default::default()
        };
        let t = tls();
        assert!(!t.is_null());
        (*t).sample = &sample;
        assert!(exec.enter(true));
        assert!(!enqueue());
        assert_eq!(get_current_pid_tgid(0, 0, 0, 0, 0), (42 << 32) | 77);
        assert_eq!(callback(false), Some(123));
        exec.leave();
        (*t).sample = core::ptr::null();
        bpftime_epoch(true);
        assert_eq!(frame.ready.load(Acquire), 0);
        bpftime_destroy_global_shm();
    }
);

#[test]
fn pid_set() {
    let slots = [const { AtomicI32::new(0) }; 1024];
    for pid in [11, 11, 22, 0, -1] {
        assert_eq!(update_pid(&slots, pid, true), pid > 0);
    }
    assert_eq!(snapshot(&slots), [11, 22].into());
    assert!(update_pid(&slots, 11, false));
    assert!(!update_pid(&slots, 11, false));
    assert_eq!(snapshot(&slots), [22].into());
    assert!(update_pid(&slots, 22, false));
    crate::tests::parallel(8, |t| {
        let start = t as i32 * 16;
        for _ in 0..200 {
            for pid in start + 1..=start + 16 {
                assert!(update_pid(&slots, pid, true));
                assert!(update_pid(&slots, pid, false));
            }
        }
    });
    assert!(snapshot(&slots).is_empty());
    for pid in 1..=128 {
        assert!(update_pid(&slots, pid, true));
    }
    assert_eq!(snapshot(&slots), (1..=128).collect());
}

fixture!(isolated, reentry_skips_once, || unsafe {
    crate::tests::with_lock(|lock| {
        let before = bpftime_shm_lock_trylock_skips();
        preserves_errno(0, || {
            assert!(bpftime_shm_lock_try_acquire(lock));
            assert!(lock.acquire_with_retries(1).is_err());
        });
        assert_eq!(bpftime_shm_lock_trylock_skips() - before, 1);
        lock.release();
    });
});

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use crate::tests::{fork, kill, mmap, munmap};
    extern "C" {
        fn getppid() -> i32;
        fn pause() -> i32;
        fn usleep(us: u32) -> i32;
        fn unshare(flags: i32) -> i32;
        fn waitid(kind: i32, pid: i32, info: *mut [u64; 16], flags: i32) -> i32;
    }

    fixture!(shared, dead_slots_and_killed_writer, || unsafe {
        let slots = [const { AtomicI32::new(0) }; 4];
        assert!(update_pid(&slots, getpid(), true));
        for _ in 0..3 {
            assert!(update_pid(&slots, child(|| true), true));
        }
        assert!(update_pid(&slots, getppid(), true));
        assert_eq!(snapshot(&slots), [getpid(), getppid()].into());
        let pid = fork();
        if pid == 0 {
            loop {
                bpftime_agent_pid(getpid(), true);
                bpftime_agent_pid(getpid(), false);
            }
        }
        assert!(pid > 0);
        usleep(50000);
        assert_eq!(kill(pid, 9), 0);
        assert_eq!(wait(pid), 9);
        for _ in 0..2 {
            assert!(bpftime_agent_pid(getpid(), true));
        }
        assert!(pid_slots(false)
            .unwrap()
            .iter()
            .any(|slot| slot.load(Acquire) == getpid()));
        assert!(bpftime_agent_pid(getpid(), false));
    });

    #[derive(Default)]
    struct Region {
        lock: ShmLock,
        inside: AtomicI32,
    }

    fixture!(
        isolated,
        dead_owner_recovery_and_live_namespace_holder,
        || unsafe {
            let size = size_of::<Region>();
            let p = mmap(null_mut(), size, 3, 0x21, -1, 0); // shared anonymous
            assert_ne!(p as isize, -1);
            for mode in ["reaped", "zombie", "namespace"] {
                p.cast::<Region>().write(Region::default());
                let region = &*p.cast::<Region>();
                let lock = &region.lock;
                assert!(lock.init());
                let (rx, tx) = std::io::pipe().unwrap();
                let pid = fork();
                if pid == 0 {
                    drop(rx);
                    use std::io::Write;
                    let mut tx = tx;
                    if mode == "namespace" {
                        if unshare(0x20000000) != 0 && unshare(0x30000000) != 0 {
                            _exit(i32::from(tx.write_all(b"s").is_err()));
                        }
                        let inner = fork();
                        if inner != 0 {
                            drop(tx);
                            _exit(i32::from(inner < 0 || wait(inner) != 0));
                        }
                    }
                    let Ok(guard) = lock.acquire() else { _exit(10) };
                    region.inside.store(1, SeqCst);
                    if tx.write_all(b"r").is_err() {
                        _exit(11)
                    }
                    drop(tx);
                    match mode {
                        "reaped" => loop {
                            pause();
                        },
                        "zombie" => {
                            kill(getpid(), 9);
                            _exit(12)
                        }
                        _ => {
                            usleep(20000);
                            region.inside.store(0, SeqCst);
                            drop(guard);
                            _exit(0)
                        }
                    }
                }
                assert!(pid > 0);
                drop(tx);
                use std::io::Read;
                let mut ready = [0];
                (&rx).read_exact(&mut ready).unwrap();
                if ready == *b"s" {
                    assert_eq!(wait(pid), 0);
                    std::eprintln!("CLONE_NEWPID unavailable, skipping live namespace case");
                    lock.destroy();
                    continue;
                }
                assert_eq!(ready, *b"r");
                if mode == "reaped" {
                    assert_eq!(kill(pid, 9), 0);
                    assert_eq!(wait(pid), 9);
                    assert!(preserves_errno(33, || bpftime_shm_lock_try_acquire(lock)));
                    lock.release();
                } else if mode == "zombie" {
                    // WEXITED | WNOWAIT: confirm death without reaping.
                    let mut info = [0; 16];
                    assert_eq!(waitid(1, pid, &mut info, 4 | 0x01000000), 0);
                    assert_eq!(info[1] as u32, 2); // CLD_KILLED
                    assert!(lock.acquire_with_retries(1).is_ok());
                    assert_eq!(wait(pid), 9);
                } else {
                    match lock.acquire() {
                        Ok(_held) => assert_eq!(region.inside.load(SeqCst), 0),
                        Err(rc) => assert_eq!(rc, -crate::sys::EBUSY as i32),
                    }
                    assert_eq!(wait(pid), 0);
                }
                assert!(lock.acquire().is_ok());
                lock.destroy();
            }
            assert_eq!(munmap(p, size), 0);
        }
    );
}

fixture!(shared, fork_excludes_writers, || unsafe {
    child(|| !CTX.writer.busy() && bpftime_global_shm_is_initialized());
    before_fork();
    assert!(create_context().is_null());
    let inert = || {
        CTX.frozen.load(Acquire)
            && !bpftime_global_shm_is_initialized()
            && create_context().is_null()
    };
    thread::spawn(move || child(inert)).join().unwrap();
    assert!(CTX.writer.busy());
    parent_fork();
    assert!(!CTX.writer.busy());
});

fixture!(shared, signal_backend_helper_admission, || {
    use bpftime_attach_common::{register_helpers, Helper};
    const FUNCTIONS: [Helper; 3] = [get_func_ip, get_attach_cookie, get_current_pid_tgid];
    unsafe extern "C" fn helpers(_: Ptr, reg: Register, ctx: Ptr) -> i32 {
        let rc = unsafe { register_helpers(reg, ctx, FUNCTIONS) };
        return_if!(rc != 0, rc);
        unsafe { reg(ctx, 205, c"custom".as_ptr(), get_func_ip as Ptr) }
    }
    let ops = Ops {
        signal: true,
        helpers: Some(helpers),
        ..Ops::default()
    };
    let ctx = create_context();
    assert_eq!(ops.publish(ctx, &[42], null_mut(), Some(|| {})), 0);
    for (id, f) in [
        (183, FUNCTIONS[0]),
        (184, FUNCTIONS[1]),
        (186, FUNCTIONS[2]),
        (205, get_func_ip),
    ] {
        let mut code = [u64::from(id) << 32 | 0x85, 0x95];
        let mut p: ProgState = unsafe { core::mem::zeroed() };
        (p.name, p.data, p.count) = (c"test".as_ptr(), code.as_mut_ptr().cast(), code.len());
        let name = p.name;
        unsafe {
            rs_prog_init(&mut p, (*config_ptr()).vm_name.as_ptr());
            assert_eq!(register_helper(&mut p, id, name, trace_printk as Ptr), 0);
            assert_eq!(rs_load(&mut p, false, null_mut()), 0);
            assert_eq!(rs_load(&mut p, true, null_mut()), -ENOTSUP as i32);
            // A replacement invalidates the previous load before readmission.
            assert_eq!(register_helper(&mut p, id, name, f as Ptr), 0);
            assert_eq!(rs_load(&mut p, true, null_mut()), INVALID);
            rs_prog_unload(&mut p, true);
        }
        assert!(signal_safe(id, f as _));
        assert!(!signal_safe(id, trace_printk as _));
    }
    assert!(!signal_safe(183, get_attach_cookie as _));
    assert!(signal_safe(173, get_func_ip as _));
    assert_eq!(close_context(ctx), 0);
    assert!(!signal_safe(183, get_func_ip as _));
    assert!(!signal_safe(205, get_func_ip as _));

    // A signal backend with allow_helper controls admission directly.
    unsafe extern "C" fn allow(_: Ptr, id: u32, p: Ptr) -> bool {
        id == 300 && p == get_current_pid_tgid as Ptr
    }
    let ctx = create_context();
    let custom = Ops {
        signal: true,
        allow_helper: Some(allow),
        ..Ops::default()
    };
    assert_eq!(custom.publish(ctx, &[43], null_mut(), Some(|| {})), 0);
    assert!(signal_safe(300, get_current_pid_tgid as _));
    assert!(!signal_safe(300, trace_printk as _));
    assert!(!signal_safe(173, get_func_ip as _));
    assert_eq!(close_context(ctx), 0);
});

fixture!(isolated, concurrent_registration, || unsafe {
    let ops: Ops = core::mem::zeroed();
    let ctx = create_context();
    assert!(!ctx.is_null());
    crate::tests::parallel(8, |i| {
        let ptr = context();
        let ty = i as i32;
        let obj = core::ptr::without_provenance_mut(i as usize + 1);
        let publish = || ops.publish(ptr, &[ty, ty + 10], obj, None::<fn()>);
        while publish() == -EBUSY as i32 {
            thread::yield_now();
        }
        assert_eq!(bpftime_backend(ptr, ty + 10), obj);
    });
    assert_eq!((*ctx.cast::<Context>()).backends().count(), 8);
});

#[cfg(map_fixtures)]
fixture!(isolated, destroy_excludes_attached_program, || unsafe {
    extern "C" fn destroy(_: Ptr) {
        CTX.readers.with_lease(|| assert!(context().is_null()));
    }
    let ctx = create_context();
    let mut ops: Ops = core::mem::zeroed();
    ops.destroy = Some(destroy);
    assert_eq!(ops.publish(ctx, &[2], null_mut(), None::<fn()>), 0);
    CTX.readers.with_lease(|| {
        let close = || bpftime_attach_ctx_destroy(context());
        assert_eq!(thread::spawn(close).join().unwrap(), -EBUSY as i32);
        bpftime_ctx_destroy(ctx);
        assert_eq!(context(), ctx);
        assert_eq!(CTX.backends().count(), 1);
    });
    bpftime_ctx_destroy(ctx);
    assert!(context().is_null());
});
