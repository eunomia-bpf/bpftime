// SPDX-License-Identifier: MIT
use super::*;
use std::collections::BTreeSet;

fn update(slots: &[AtomicI32], pid: i32, add: bool) -> bool {
    unsafe { bpftime_rs_pid_update(slots.as_ptr().cast(), slots.len(), pid, add) }
}
fn snapshot(slots: &[AtomicI32]) -> BTreeSet<i32> {
    slots
        .iter()
        .map(|s| s.load(SeqCst))
        .filter(|p| *p > 0)
        .collect()
}

#[test]
fn reused_descriptor_and_abandoned_install() {
    shared(|| unsafe {
        let slots = segment::table();
        let open = || bpftime_tracepoint_create(7, 1, 1);
        assert_eq!(open(), 7);
        let old = fd_ticket(7);
        let mut link: Link = core::mem::zeroed();
        link.bindings = [(7, old); 3];
        assert!(link.valid());
        bpftime_close(7);
        assert!(!link.valid());
        assert_eq!(open(), 7);
        assert!(!link.valid());
        child(|| handler_manager::claim_live(slots, 7));
        bpftime_epoch(true);
        assert_eq!(open(), 7);
    })
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn queued_frame_expires_and_replay_keeps_sample() {
    isolated(|| unsafe {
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
        assert!(bpftime_enter_bpf_exec(true));
        let enqueue = || sys::tail::offload(&p, ctx.cast(), 8, Some(1), 4);
        assert!(enqueue());
        let frame = &bpftime_async_slot(platform::tls().slot.get())
            .as_ref()
            .unwrap()
            .frame;
        assert_eq!(frame.target_ticket, p.ticket);
        bpftime_leave_bpf_exec();
        assert_eq!(frame.ready.load(Acquire), 1);
        let mut sample: PerfSample = core::mem::zeroed();
        sample.pid = 42;
        sample.tid = 77;
        sample.has_cookie = true;
        sample.attach_cookie = 123;
        (*tls()).sample = &sample;
        assert!(bpftime_enter_bpf_exec(true));
        assert!(!enqueue());
        assert_eq!(bpftime_get_current_pid_tgid(0, 0, 0, 0, 0), (42 << 32) | 77);
        let mut value = 0;
        assert_eq!(bpftime_get_current_thread_cookie(&mut value), 1);
        assert_eq!(value, 123);
        bpftime_leave_bpf_exec();
        (*tls()).sample = core::ptr::null();
        bpftime_epoch(true);
        assert_eq!(frame.ready.load(Acquire), 0);
        bpftime_destroy_global_shm();
    })
}

#[test]
fn pid_set() {
    let slots = [const { AtomicI32::new(0) }; 1024];
    for pid in [11, 11, 22, 0, -1] {
        assert_eq!(update(&slots, pid, true), pid > 0);
    }
    assert_eq!(snapshot(&slots), [11, 22].into());
    assert!(update(&slots, 11, false));
    assert!(!update(&slots, 11, false));
    assert_eq!(snapshot(&slots), [22].into());
    assert!(update(&slots, 22, false));
    thread::scope(|scope| {
        for t in 0..8 {
            let slots = &slots;
            scope.spawn(move || {
                for _ in 0..200 {
                    for pid in 1 + t * 16..=16 + t * 16 {
                        assert!(update(slots, pid, true));
                        assert!(update(slots, pid, false));
                    }
                }
            });
        }
    });
    assert!(snapshot(&slots).is_empty());
    for pid in 1..=128 {
        assert!(update(&slots, pid, true));
    }
    assert_eq!(snapshot(&slots), (1..=128).collect());
}

#[test]
fn reentry_skips_once() {
    isolated(|| unsafe {
        let lock = ShmLock::default();
        assert!(lock.init());
        let before = bpftime_shm_lock_trylock_skips();
        preserves_errno(0, || {
            assert!(bpftime_shm_lock_try_acquire(&lock));
            assert!(lock.try_lock_bounded(1).is_none());
        });
        assert_eq!(bpftime_shm_lock_trylock_skips() - before, 1);
        bpftime_shm_lock_release(&lock);
        lock.destroy();
    })
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    extern "C" {
        fn getppid() -> i32;
        fn kill(pid: i32, sig: i32) -> i32;
        fn pause() -> i32;
        fn usleep(us: u32) -> i32;
        fn unshare(flags: i32) -> i32;
        fn waitid(kind: i32, pid: i32, info: *mut [u64; 16], flags: i32) -> i32;
    }

    #[test]
    fn dead_slots_and_killed_writer() {
        shared(|| unsafe {
            let slots = [const { AtomicI32::new(0) }; 4];
            assert!(update(&slots, getpid(), true));
            for _ in 0..3 {
                assert!(update(&slots, child(|| true), true));
            }
            assert!(update(&slots, getppid(), true));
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
            assert!(core::slice::from_raw_parts(bpftime_pid_slots(false), 1024).contains(&getpid()));
            assert!(bpftime_agent_pid(getpid(), false));
        });
    }

    #[derive(Default)]
    struct Region {
        lock: ShmLock,
        inside: AtomicI32,
    }

    #[test]
    fn dead_owner_recovery_and_live_namespace_holder() {
        isolated(|| unsafe {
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
                    if bpftime_shm_lock_acquire(lock, true) != 0 {
                        _exit(10)
                    }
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
                            bpftime_shm_lock_release(lock);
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
                    bpftime_shm_lock_release(lock);
                } else {
                    if mode == "zombie" {
                        // WEXITED | WNOWAIT: confirm death before blocking, without reaping.
                        let mut info = [0; 16];
                        assert_eq!(waitid(1, pid, &mut info, 4 | 0x01000000), 0);
                        assert_eq!(info[1] as u32, 2); // CLD_KILLED
                    }
                    let held = lock.acquire(true).unwrap();
                    if mode == "namespace" {
                        assert_eq!(region.inside.load(SeqCst), 0);
                    }
                    drop(held);
                }
                assert!(lock.acquire(true).is_ok());
                if mode != "reaped" {
                    assert_eq!(wait(pid), if mode == "zombie" { 9 } else { 0 });
                }
                lock.destroy();
            }
            assert_eq!(munmap(p, size), 0);
        })
    }
}
