// SPDX-License-Identifier: MIT
use super::*;
use std::time::Duration;
unsafe extern "C" {
    safe fn eventfd(init: u32, flags: i32) -> i32;
    safe fn pthread_self() -> usize;
    fn pthread_kill(tid: usize, sig: i32) -> i32;
    fn sigpending(mask: &mut Mask) -> i32;
}
fn source(rb: bool) -> i32 {
    if rb {
        return ring();
    }
    let fd = check(probe_event(-1, 0, b"", 0, 1, 0));
    assert!(perf_data(fd)
        .expect("ok")
        .ensure_mapping(2 * getpagesize() as usize)
        .is_ok());
    fd
}
fn submit(fd: i32) {
    unsafe {
        if map_type(fd) == RINGBUF {
            let entry = helper_entries(1)
                .iter()
                .find(|entry| entry.id == 130)
                .expect("ok");
            let output: Helper = core::mem::transmute(entry.func);
            assert_eq!(output(fd as u64, &42u64 as *const u64 as u64, 8, 0, 0), 0);
        } else {
            assert_eq!(perf_output(fd, &42u64.to_ne_bytes()), 0)
        }
    }
}
fn add(ep: i32, fd: i32, id: u64) {
    assert_eq!(local_epoll::add(fd, ep, || id, map_type(fd) == RINGBUF), 0);
}
pub(crate) fn mask() -> Mask {
    let mut m = [0; 16];
    assert_eq!(pthread_sigmask(2, None, Some(&mut m)), 0);
    m
}
pub(crate) fn set(how: i32, bits: u64) {
    let mut m = [0; 16];
    m[0] = bits;
    assert_eq!(pthread_sigmask(how, Some(&m), None), 0)
}
#[test]
fn ready_once_and_restore_mask() {
    session(|| unsafe {
        const UNUSED: Event = Event {
            events: 4,
            data: 99,
        };
        let old = mask();
        for rb in [false, true] {
            for (n, ready) in [(0, 0), (1, 0), (1, 1), (2, 2)] {
                let ep = check(bpftime_epoll_create());
                let mut fds = vec![ep];
                for i in 0..n {
                    let fd = source(rb);
                    add(ep, fd, i + 1);
                    if i < ready {
                        submit(fd)
                    }
                    fds.push(fd);
                }
                for mixed in [0, 1 << 14 | 1 << 9] {
                    let mut before = old;
                    before[0] = old[0] & !(2 | 1 << 14) | mixed;
                    let waits: &[(i32, i32)] = match ready {
                        0 => &[(4, 0), (4, 1)],
                        1 => &[(4, 0), (4, 1000), (4, -1)],
                        _ => &[(4, 0), (4, 1000), (4, -1), (1, 0), (1, 1000)],
                    };
                    for &(cap, t) in waits {
                        for _ in 0..2 {
                            let mut events = [UNUSED; 5];
                            assert_eq!(pthread_sigmask(2, Some(&before), None), 0);
                            let count = bpftime_epoll_wait(ep, events.as_mut_ptr(), cap, t);
                            let mut after = [0; 16];
                            assert_eq!(pthread_sigmask(2, Some(&old), Some(&mut after)), 0);
                            assert_eq!(after, before);
                            assert_eq!(count, cap.min(ready as i32));
                            let mut seen = 0;
                            for e in &events[..count as usize] {
                                let id = e.data;
                                assert!(e.events == 1 && (1..=ready).contains(&id));
                                assert_eq!(seen & (1 << id), 0);
                                seen |= 1 << id;
                            }
                            assert!(events[cap as usize..].iter().all(|e| *e == UNUSED));
                        }
                    }
                }
                for fd in fds {
                    release(fd)
                }
            }
        }
    })
}
fn create() -> i32 {
    check(unsafe { call(EPOLL_CREATE1, [CLOEXEC.into(), 0, 0, 0, 0, 0]) })
}
fn ctl(ep: i32, fd: i32, ev: &mut Event) -> i32 {
    let p = core::ptr::from_mut(ev) as i64;
    unsafe { call(EPOLL_CTL, [ep.into(), 1, fd.into(), p, 0, 0]) }
}
fn wait(ep: i32, ev: &mut Event, t: i32) -> i32 {
    let p = core::ptr::from_mut(ev) as i64;
    unsafe { call(EPOLL_PWAIT, [ep.into(), p, 1, t.into(), 0, 0]) }
}

#[test]
fn invalid_timeout_and_reuse_during_wait() {
    session(|| unsafe {
        let ep = create();
        let mut event = Event::default();
        let owner = local_epoll::owner(ep).expect("poll");
        // A negative hook timeout must survive an empty first poll.
        let polled = core::cell::Cell::new(false);
        let ready = || i32::from(polled.replace(true));
        let mut slot = [MaybeUninit::new(event)];
        assert_eq!(wait_events(owner, &mut slot, -2, ready), 1);

        // Keep the standalone wait bounded even if it loses validation.
        let fd = ring();
        add(ep, fd, 7);
        submit(fd);
        fail(bpftime_epoll_wait(ep, &mut event, 1, -2), EINVAL);
        assert_eq!(wait(ep, &mut event, -2), 1);

        let host = || {
            release(ep);
            assert_eq!(create(), ep);
            1
        };
        assert_eq!(wait_events(owner, &mut slot, 0, host), -EBADF);
        release(ep);
        release(fd);
    })
}

#[test]
fn registration_lifetime() {
    session(|| unsafe {
        let ep = check(bpftime_epoll_create());
        let fd = ring();
        add(ep, fd, 7);
        release(check(fcntl(2, 0, 3)));
        let copy = check(maps_dup(fd, -1));
        release(fd);
        assert_eq!(local_epoll::is_epoll(ep), 1);
        let mut ev = [Event::default(); 4];
        let poll = |out: &mut [Event; 4]| bpftime_epoll_wait(ep, out.as_mut_ptr(), 4, 0);
        submit(copy);
        assert_eq!(poll(&mut ev), 1);
        assert_eq!({ ev[0].data }, 7);
        release(copy);
        for rb in [true, false] {
            let fd = source(rb);
            add(ep, fd, 9);
            release(fd);
            let reused = source(rb);
            assert_eq!(fd, reused);
            submit(reused);
            assert_eq!(poll(&mut ev), 0);
            release(reused);
        }
        let (registered, other) = (ring(), ring());
        add(ep, registered, 7);
        local_epoll::on_replace(registered, 0);
        assert_eq!(maps_dup(other, registered), registered);
        submit(other);
        assert_eq!(poll(&mut ev), 0);
        // Cancel the outer ADD while publishing and install a ready registration.
        let cancel = || {
            local_epoll::on_replace(registered, 0);
            add(ep, other, 11);
            assert_eq!(poll(&mut ev), 1);
            10
        };
        assert_eq!(local_epoll::add(registered, ep, cancel, true), -EBADF);
        assert_eq!(poll(&mut ev), 1);
        assert_eq!({ ev[0].data }, 11);
        let stale = local_epoll::owner(ep).expect("poll");
        let close_during_add = || {
            local_epoll::on_replace(ep, 0);
            42
        };
        assert_eq!(local_epoll::add(other, ep, close_during_add, true), -EBADF);
        assert_eq!(local_epoll::poll(stale, 1, |_, _| panic!()), -EBADF);
        assert_eq!(maps_dup(other, ep), ep);
        assert_eq!(local_epoll::is_epoll(ep), 0);
        assert_eq!(map_type(ep), RINGBUF);
        for fd in [registered, ep] {
            release(fd)
        }
        for nr in [DUP3, 33] {
            if nr == 33 && !X86 {
                continue;
            }
            let ep = create();
            add(ep, other, 7);
            assert_eq!(call(nr, [other.into(), ep.into(), 0, 0, 0, 0]), ep);
            assert_eq!(map_type(ep), RINGBUF);
            release(ep);
            assert_eq!(local_epoll::is_epoll(ep), 0);
            assert_eq!(local_epoll::create(ep), ep);
            assert!(local_epoll::close(ep));
        }
        release(other);
    })
}
#[test]
fn kernel_ready_after_64() {
    session(|| {
        let eps: Vec<_> = (0..70).map(|_| create()).collect();
        let ep = eps[69];
        assert_eq!(local_epoll::is_epoll(eps[0]), 1);
        assert_eq!(local_epoll::is_epoll(ep), 1);
        let fd = check(eventfd(1, CLOEXEC));
        let mut ev = Event {
            events: 1,
            data: fd as u64,
        };
        assert_eq!(ctl(ep, fd, &mut ev), 0);
        ev = Event::default();
        assert_eq!(wait(ep, &mut ev, 0), 1);
        assert_eq!({ ev.data }, fd as u64);
        release(fd);
        for ep in eps {
            release(ep)
        }
    })
}

static SEEN: AtomicBool = AtomicBool::new(false);
extern "C" fn seen(_: i32) {
    SEEN.store(true, Relaxed)
}
#[test]
fn stop_signals() {
    isolated(
        &["blocked", "delayed", "between", "ignore", "default-term"],
        |mode| unsafe {
            assert!(active());
            let ep = create();
            assert_eq!(local_epoll::is_epoll(ep), 1);
            let mut ev = Event::default();
            if matches!(mode, "ignore" | "default-term") {
                set(1, 1 << 14);
                assert_ne!(signal(15, usize::from(mode == "ignore")), usize::MAX);
                INTERRUPT.store(15, Relaxed);
                assert_eq!(wait(ep, &mut ev, 20), 0);
                assert_eq!(INTERRUPT.load(Relaxed), 0);
                return;
            }
            let blocked = mode == "blocked";
            assert_ne!(signal(2, seen as *const () as usize), usize::MAX);
            set(if blocked { 0 } else { 1 }, 2);
            let before = mask()[0];
            let pending = || {
                let mut m = [0; 16];
                assert_eq!(sigpending(&mut m), 0);
                m[0] & 2 != 0
            };
            if mode == "between" {
                INTERRUPT.store(2, Relaxed);
                fail(wait(ep, &mut ev, 100), 4);
                assert_eq!(INTERRUPT.load(Relaxed), 0);
            } else {
                let fd = source(false);
                add(ep, fd, 1);
                let tid = pthread_self();
                let sender = if blocked {
                    submit(fd);
                    assert_eq!(raise(2), 0);
                    assert!(pending());
                    None
                } else {
                    Some(thread::spawn(move || {
                        thread::sleep(Duration::from_millis(30));
                        assert_eq!(pthread_kill(tid, 2), 0);
                    }))
                };
                let rc = bpftime_epoll_wait(ep, &mut ev, 1, 1000);
                if let Some(sender) = sender {
                    fail(rc, 4);
                    sender.join().expect("join")
                } else {
                    assert_eq!(rc, 1)
                }
            }
            assert_eq!(SEEN.load(Relaxed), !blocked);
            assert_eq!(pending(), blocked);
            assert_eq!(mask()[0], before);
        },
    )
}
#[test]
fn signal_close_during_ctl() {
    static TARGET: AtomicI32 = AtomicI32::new(-1);
    extern "C" fn retire(_: i32) {
        let rc = fd::close_handle(TARGET.load(Relaxed), false);
        TARGET.store(if rc == 0 { -1 } else { -2 }, Release);
    }
    session(|| unsafe {
        set(1, 1 << 13);
        assert_ne!(signal(14, retire as *const () as usize), usize::MAX);
        let fd = source(false);
        submit(fd);
        let tid = pthread_self();
        for _ in 0..100 {
            let ep = create();
            let mut ev = Event {
                events: 1,
                data: 42,
            };
            assert_eq!(local_epoll::is_epoll(ep), 1);
            assert_eq!(bpftime_epoll_wait(ep, &mut ev, 1, 0), 0);
            assert_eq!(ctl(ep, fd, &mut ev), 0);
            assert_eq!(bpftime_epoll_wait(ep, &mut ev, 1, 0), 1);
            assert_eq!({ ev.data }, 42);
            TARGET.store(ep, Release);
            let sender = thread::spawn(move || {
                thread::sleep(Duration::from_micros(50));
                assert_eq!(pthread_kill(tid, 14), 0);
            });
            while TARGET.load(Acquire) >= 0 {
                ctl(ep, fd, &mut ev);
            }
            sender.join().expect("join");
            assert_eq!(TARGET.load(Relaxed), -1);
            assert_eq!((local_epoll::is_epoll(ep), fcntl(ep, 1)), (0, -1));
        }
    })
}
