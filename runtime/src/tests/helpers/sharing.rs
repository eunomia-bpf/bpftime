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
    struct TestBackend(Points<i32>);
    impl Attach for TestBackend {
        fn parse(&self, _: &CStr) -> Result<usize, i32> {
            Ok(0)
        }
        fn attach(
            &self,
            g: &mut AttachGuard,
            cb: Callback,
            event: usize,
            ty: i32,
        ) -> Result<i32, i32> {
            self.0.attach(g, (event, ty), ty, cb, |id, _, _| {
                *id = ty;
                (ty, false)
            })
        }
        fn detach(&self, g: &mut AttachGuard, id: i32) -> i32 {
            self.0.detach(g, id, |ty, _, _| {
                // Close the earlier link after refresh has already visited it.
                if *ty == 9 {
                    bpftime_close(7);
                }
                0
            })
        }
        fn destroy(&self, g: &mut AttachGuard, _: bool) {
            unsafe { self.0.reclaim(g) };
        }
    }
    static BACKEND: TestBackend = TestBackend(Points::new());
    shared(|| unsafe {
        let ctx = create_context();
        assert_eq!(register_attach(ctx, &[8, 9], &BACKEND), 0);
        let code = [0xb7u64, 0x95];
        assert_eq!(
            bpftime_progs_create(4, code.as_ptr().cast(), 2, c"test".as_ptr(), 2),
            4
        );
        for fd in [5, 6] {
            assert_eq!(custom_event(fd, fd + 3, c"test"), fd);
            assert_eq!(attach_link(fd + 2, fd, 4, None, 0), fd + 2);
        }
        assert_eq!(ctx_run(ctx, 0, -1), 0);
        assert_eq!(with_attach_writer(|g| BACKEND.0.link_count(g)), Some(2));
        test(ctx, &BACKEND.0);
        assert_eq!(close_context(ctx), 0);
    });
}

fixture!(
    with_links,
    close_during_refresh_detaches_both_links,
    |ctx, points| {
        bpftime_close(8);
        assert_eq!(ctx_run(ctx, 0, -1), 0);
        assert_eq!(ctx_run(ctx, 0, -1), 0);
        assert_eq!(with_attach_writer(|g| points.link_count(g)), Some(0));
    }
);

fixture!(
    with_links,
    busy_destroy_preserves_tail_target_and_detach_retry,
    |ctx, points| {
        // Link 7 detaches first. Keep link 8 active through both reset paths.
        let target = points.targets().find(|p| p.key.1 == 9).expect("find");
        target.calls.with_lease(|| {
            assert_eq!(ctx_run(ctx, 5, -1), -EBUSY as i32);
            assert_eq!(close_context(ctx), -EBUSY as i32);
            assert_eq!(attached_program(4, |p| p.fd), Some(4));
        });
        assert_eq!(ctx_run(ctx, 3, 8), 0);
    }
);

fixture!(shared, perf_link_close_preserves_target, || unsafe {
    let code = [0xb7u64, 0x95];
    let add_prog =
        |fd, name: &CStr| bpftime_progs_create(fd, code.as_ptr().cast(), 2, name.as_ptr(), 2);
    assert_eq!((add_prog(4, c"close"), add_prog(7, c"sibling")), (4, 7));
    assert_eq!(bpftime_uprobe_create(5, -1, c"".as_ptr(), 0, false, 0), 5);
    assert_eq!(
        (
            attach_link(6, 5, 4, Some(0), 0),
            attach_link(8, 5, 7, Some(0), 0)
        ),
        (6, 8)
    );
    bpftime_close(6);
    assert!(is_perf_event(5) && is_program(4) && has_handler(8, 2));
    assert_eq!(attach_link(6, 5, 4, Some(0), 0), 6);
    bpftime_close(4);
    assert!(!has_handler(6, 2) && is_perf_event(5) && has_handler(8, 2) && is_program(7));
    bpftime_close(5);
    assert!(!is_perf_event(5) && !has_handler(8, 2) && is_program(7));
    bpftime_close(7);
});

fixture!(
    shared,
    failed_program_load_is_quiet_until_ticket_replacement,
    || unsafe {
        let ctx = create_context();
        let bad = [0u64, 0];
        assert_eq!(
            bpftime_progs_create(4, bad.as_ptr().cast(), 2, c"bad".as_ptr(), 2),
            4
        );
        let messages = || {
            let mut records = [LogRecord::EMPTY; 32];
            let count = drain_logs(&mut records);
            let matching = |needle: &[u8]| {
                records[..count]
                    .iter()
                    .filter(|record| {
                        record.data[..record.len as usize]
                            .windows(needle.len())
                            .any(|window| window == needle)
                    })
                    .count()
            };
            (
                matching(b"load failed"),
                matching(b"could not be instantiated"),
            )
        };
        assert_eq!(ctx_run(ctx, 0, -1), 1);
        assert_eq!(messages(), (1, 1));
        assert_eq!(ctx_run(ctx, 2, -1), 0);
        assert_eq!(messages(), (0, 0));
        assert_eq!(ctx_run(ctx, 0, -1), 1);
        assert_eq!(messages(), (0, 0));
        bpftime_close(4);
        let good = [0xb7u64, 0x95];
        assert_eq!(
            bpftime_progs_create(4, good.as_ptr().cast(), 2, c"good".as_ptr(), 2),
            4
        );
        assert_eq!(ctx_run(ctx, 2, -1), 0);
        assert_eq!(with_program(ctx, 4, |program| program.fd), Some(4));
        assert_eq!(messages(), (0, 0));
        assert_eq!(close_context(ctx), 0);
        bpftime_close(4);
    }
);

fixture!(shared, late_mapped_event_retries_and_attaches, || unsafe {
    struct LateBackend {
        mapped: std::sync::atomic::AtomicBool,
        attaches: AtomicUsize,
    }
    impl Attach for LateBackend {
        fn parse(&self, _: &CStr) -> Result<usize, i32> {
            Ok(0)
        }
        fn is_mapped(&self, _: &CStr) -> bool {
            self.mapped.load(SeqCst)
        }
        fn attach(&self, _: &mut AttachGuard, _: Callback, _: usize, _: i32) -> Result<i32, i32> {
            Ok(self.attaches.fetch_add(1, SeqCst) as i32)
        }
        fn detach(&self, _: &mut AttachGuard, _: i32) -> i32 {
            0
        }
    }
    static BACKEND: LateBackend = LateBackend {
        mapped: std::sync::atomic::AtomicBool::new(false),
        attaches: AtomicUsize::new(0),
    };
    let ctx = create_context();
    assert_eq!(register_attach(ctx, &[6], &BACKEND), 0);
    let code = [0xb7u64, 0x95];
    assert_eq!(
        bpftime_progs_create(4, code.as_ptr().cast(), 2, c"late".as_ptr(), 2),
        4
    );
    assert_eq!(probe_event(5, local_pid(), b"late", 0, 6, 0), 5);
    assert_eq!(attach_link(6, 5, 4, None, 0), 6);
    assert_eq!(ctx_run(ctx, 1, -1), 0);
    assert_eq!(BACKEND.attaches.load(SeqCst), 0);
    BACKEND.mapped.store(true, SeqCst);
    assert_eq!(ctx_run(ctx, 1, -1), 0);
    assert_eq!(BACKEND.attaches.load(SeqCst), 1);
    assert_eq!(ctx_run(ctx, 1, -1), 0);
    assert_eq!(BACKEND.attaches.load(SeqCst), 1);
    assert_eq!(close_context(ctx), 0);
    bpftime_close(6);
    bpftime_close(5);
    bpftime_close(4);
});

fixture!(
    shared,
    uprobe_target_pid_filters_all_uprobe_types,
    || unsafe {
        struct Count(AtomicUsize);
        impl Attach for Count {
            fn parse(&self, _: &CStr) -> Result<usize, i32> {
                Ok(0)
            }
            fn attach(
                &self,
                _: &mut AttachGuard,
                _: Callback,
                _: usize,
                _: i32,
            ) -> Result<i32, i32> {
                Ok(self.0.fetch_add(1, SeqCst) as i32)
            }
            fn detach(&self, _: &mut AttachGuard, _: i32) -> i32 {
                self.0.fetch_sub(1, SeqCst);
                0
            }
        }
        static COUNT: Count = Count(AtomicUsize::new(0));
        let ctx = create_context();
        assert_eq!(register_attach(ctx, &UPROBE_TYPES, &COUNT), 0);
        let code = [0x0000_002a_0000_00b7u64, 0x95];
        assert_eq!(
            bpftime_progs_create(4, code.as_ptr().cast(), 2, c"pid".as_ptr(), 2),
            4
        );
        let cur = local_pid();
        for (pid, want) in [(if cur == 1 { 2 } else { 1 }, 0), (cur, UPROBE_TYPES.len())] {
            for (idx, &ty) in UPROBE_TYPES.iter().enumerate() {
                let (ev_fd, lnk_fd) = (10 + idx as i32, 20 + idx as i32);
                assert_eq!(probe_event(ev_fd, pid, &[], 0, ty, 0), ev_fd);
                assert_eq!(attach_link(lnk_fd, ev_fd, 4, None, 0), lnk_fd);
            }
            assert_eq!((ctx_run(ctx, 0, -1), COUNT.0.load(SeqCst)), (0, want));
            for idx in 0..UPROBE_TYPES.len() as i32 {
                bpftime_close(20 + idx);
                bpftime_close(10 + idx);
            }
        }
        assert_eq!(close_context(ctx), 0);
    }
);

fixture!(shared, reused_descriptor_and_abandoned_install, || unsafe {
    let slots = segment::table();
    let open = || probe_event(7, 1, &[], 1, 2, 0);
    assert_eq!(open(), 7);
    let old = fd_ticket(7);
    let bindings = [(7, old); 3];
    let valid = |b: &[(i32, u64); 3]| b.iter().all(|&(fd, t)| t == fd_ticket(fd));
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
        let mut p = ProgState::default();
        let mut code = 0x95u64;
        let ctx = &raw mut code;
        p.fd = bpftime_progs_create(7, ctx.cast(), 1, c"tail".as_ptr(), 2);
        assert_eq!(p.fd, 7);
        p.ticket = fd_ticket(7);
        p.label.as_flattened_mut()[..4].copy_from_slice(b"tail");
        let exec = execution_tls().expect("ok");
        assert!(exec.enter(true));
        let enqueue = || crate::prog::tail::offload(&p, b"tail", &code.to_ne_bytes(), Some(1), 4);
        assert!(enqueue());
        let frame = &ring_slot(bpftime_async_ring(), exec.slot.get())
            .as_ref()
            .expect("ok")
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
        let state = thread_state().expect("ok");
        state.sample.set(&sample);
        assert!(exec.enter(true));
        assert!(!enqueue());
        assert_eq!(get_current_pid_tgid(0, 0, 0, 0, 0), (42 << 32) | 77);
        assert_eq!(callback(false), Some(123));
        exec.leave();
        state.sample.set(core::ptr::null());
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
        assert!(with_pid_slots(false, |slots| {
            slots.iter().any(|slot| slot.load(Acquire) == getpid())
        })
        .expect("ok"));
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
                let (rx, tx) = std::io::pipe().expect("pipe");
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
                (&rx).read_exact(&mut ready).expect("ok");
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
    thread::spawn(move || child(inert)).join().expect("join");
    assert!(CTX.writer.busy());
    parent_fork();
    assert!(!CTX.writer.busy());
});

fixture!(shared, signal_backend_helper_admission, || {
    const HELPERS: [(u32, &CStr, Helper); 4] = [
        (183, c"a", get_func_ip),
        (184, c"b", get_attach_cookie),
        (186, c"c", get_current_pid_tgid),
        (205, c"d", get_func_ip),
    ];
    struct SignalBackend;
    impl Attach for SignalBackend {
        fn flags(&self) -> u8 {
            ATTACH_SIGNAL
        }
        fn helpers(&self) -> &'static [(u32, &'static CStr, Helper)] {
            &HELPERS
        }
    }
    static BACKEND: SignalBackend = SignalBackend;
    let ctx = create_context();
    assert_eq!(register_attach(ctx, &[42], &BACKEND), 0);
    for (id, label, func) in HELPERS {
        let mut code = [u64::from(id) << 32 | 0x85, 0x95];
        let mut prog = ProgState::default();
        prog.label.as_flattened_mut()[..4].copy_from_slice(b"test");
        (prog.data, prog.count) = (
            core::ptr::NonNull::new(code.as_mut_ptr().cast()),
            code.len(),
        );
        let ptr = func as Ptr;
        unsafe {
            let vm = CStr::from_ptr((*config_ptr()).vm_name.as_ptr());
            let insns = core::slice::from_raw_parts_mut(code.as_mut_ptr().cast(), prog.count);
            prog.init_vm(b"test", insns, Some(vm));
            let bad_fn = core::mem::transmute::<Ptr, Helper>(trace_printk as Ptr);
            assert_eq!(register_helper(&mut prog, id, label, bad_fn), 0);
            assert_eq!(prog::vm::load_prog(Ok(&mut prog), false), 0);
            assert_eq!(prog::vm::load_prog(Err(&prog), false), -ENOTSUP as i32);
            // A replacement invalidates the previous load before readmission.
            assert_eq!(register_helper(&mut prog, id, label, func), 0);
            assert_eq!(prog::vm::load_prog(Err(&prog), false), INVALID);
            rs_prog_unload(&mut prog, true);
        }
        assert!(
            signal_safe(id, ptr as usize) && !signal_safe(id, trace_printk as *const () as usize)
        );
    }
    assert!(
        !signal_safe(183, get_attach_cookie as *const () as usize)
            && signal_safe(173, get_func_ip as *const () as usize)
    );
    assert_eq!(close_context(ctx), 0);
    assert!(
        !signal_safe(183, get_func_ip as *const () as usize)
            && !signal_safe(205, get_func_ip as *const () as usize)
    );
});

fixture!(isolated, concurrent_registration, || unsafe {
    struct Slot;
    impl Attach for Slot {
        fn parse(&self, _: &CStr) -> Result<usize, i32> {
            Ok(0)
        }
        fn attach(&self, _: &mut AttachGuard, _: Callback, _: usize, _: i32) -> Result<i32, i32> {
            Ok(0)
        }
        fn detach(&self, _: &mut AttachGuard, _: i32) -> i32 {
            0
        }
    }
    static SLOTS: [Slot; 8] = [Slot, Slot, Slot, Slot, Slot, Slot, Slot, Slot];
    let ctx = create_context();
    assert!(!ctx.is_null());
    crate::tests::parallel(8, |i| {
        let ptr = context();
        let ty = i as i32;
        let publish = || register_attach(ptr, &[ty, ty + 10], &SLOTS[i as usize]);
        while publish() == -EBUSY as i32 {
            thread::yield_now();
        }
        assert!(has_backend(ptr, ty + 10));
    });
    assert_eq!((*ctx.cast::<Context>()).backends().count(), 8);
});

#[cfg(map_fixtures)]
fixture!(isolated, destroy_excludes_attached_program, || {
    struct DestroyCheck;
    impl Attach for DestroyCheck {
        fn parse(&self, _: &CStr) -> Result<usize, i32> {
            Ok(0)
        }
        fn attach(&self, _: &mut AttachGuard, _: Callback, _: usize, _: i32) -> Result<i32, i32> {
            Ok(0)
        }
        fn detach(&self, _: &mut AttachGuard, _: i32) -> i32 {
            0
        }
        fn destroy(&self, _: &mut AttachGuard, close: bool) {
            if close {
                CTX.readers.with_lease(|| assert!(context().is_null()));
            }
        }
    }
    static CHECK: DestroyCheck = DestroyCheck;
    let ctx = create_context();
    assert_eq!(register_attach(ctx, &[2], &CHECK), 0);
    CTX.readers.with_lease(|| {
        let close = || bpftime_attach_ctx_destroy(context());
        assert_eq!(thread::spawn(close).join().expect("join"), -EBUSY as i32);
        close_context(ctx);
        assert_eq!(context(), ctx);
        assert_eq!(CTX.backends().count(), 1);
    });
    close_context(ctx);
    assert!(context().is_null());
});
