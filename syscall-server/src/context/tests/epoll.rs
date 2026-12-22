// SPDX-License-Identifier: MIT
use super::*;
use std::time::Duration;
unsafe extern "C" {
    fn bpftime_add_software_perf_event(cpu: i32, sample: i32, config: i64) -> i32;
    fn bpftime_perf_event_output(fd: i32, data: *const u64, len: usize) -> i32;
    fn bpftime_ringbuf_reserve(fd: i32, n: u64) -> Ptr;
    fn bpftime_ringbuf_submit(fd: i32, data: Ptr, flags: i32);
    fn eventfd(init: u32, flags: i32) -> i32;
    fn pthread_self() -> usize;
    fn pthread_kill(tid: usize, sig: i32) -> i32;
    fn sigpending(mask: *mut Mask) -> i32;
    fn raise(sig: i32) -> i32;
}
fn source(rb: bool) -> i32 {
    if rb {
        return ring();
    }
    unsafe {
        let fd = check(bpftime_add_software_perf_event(0, 0, 0));
        assert!(!bpftime_get_software_perf_event_raw_buffer(
            fd,
            2 * getpagesize() as usize,
            null_mut()
        )
        .is_null());
        fd
    }
}
fn submit(fd: i32) {
    unsafe {
        if bpftime_is_ringbuf_map(fd) != 0 {
            let p = bpftime_ringbuf_reserve(fd, 8);
            assert!(!p.is_null());
            p.cast::<u64>().write(42);
            bpftime_ringbuf_submit(fd, p, 0);
        } else {
            assert_eq!(bpftime_perf_event_output(fd, &42, 8), 0)
        }
    }
}
fn add(ep: i32, fd: i32, id: u64) {
    let register = if bpftime_is_ringbuf_map(fd) != 0 {
        bpftime_add_ringbuf_fd_to_epoll
    } else {
        bpftime_add_software_perf_event_fd_to_epoll
    };
    assert_eq!(register(fd, ep, id), 0);
}
fn mask() -> Mask {
    let mut m = [0; 16];
    assert_eq!(unsafe { pthread_sigmask(2, null(), &mut m) }, 0);
    m
}
fn set(how: i32, bits: u64) {
    let mut m = [0; 16];
    m[0] = bits;
    assert_eq!(unsafe { pthread_sigmask(how, &m, null_mut()) }, 0)
}
#[test]
fn ready_once_and_restore_mask() {
    session(|| unsafe {
        let old = mask()[0];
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
                    let before = old & !(2 | 1 << 14) | mixed;
                    let waits: &[(i32, i32)] = match ready {
                        0 => &[(4, 0), (4, 1)],
                        1 => &[(4, 0), (4, 1000), (4, -1)],
                        _ => &[(4, 0), (4, 1000), (4, -1), (1, 0), (1, 1000)],
                    };
                    for &(cap, t) in waits {
                        for _ in 0..2 {
                            let mut events = [const {
                                Event {
                                    events: 4,
                                    data: 99,
                                }
                            }; 5];
                            set(2, before);
                            let count = bpftime_epoll_wait(ep, events.as_mut_ptr(), cap, t);
                            assert_eq!(mask()[0], before);
                            set(2, old);
                            assert_eq!(count, cap.min(ready as i32));
                            let mut seen = 0;
                            for e in &events[..count as usize] {
                                let id = e.data;
                                assert!(e.events == 1 && (1..=ready).contains(&id));
                                assert_eq!(seen & (1 << id), 0);
                                seen |= 1 << id;
                            }
                            assert!(events[cap as usize..]
                                .iter()
                                .all(|e| e.events == 4 && e.data == 99));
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
    unsafe {
        call(
            EPOLL_CTL,
            [ep.into(), 1, fd.into(), ev as *mut Event as i64, 0, 0],
        )
    }
}
fn wait(ep: i32, ev: &mut Event, t: i32) -> i32 {
    unsafe {
        call(
            EPOLL_PWAIT,
            [ep.into(), ev as *mut Event as i64, 1, t.into(), 0, 0],
        )
    }
}

#[test]
fn registration_lifetime() {
    session(|| unsafe {
        let ep = check(bpftime_epoll_create());
        let fd = ring();
        add(ep, fd, 7);
        release(check(fcntl(2, 0, 3)));
        let copy = check(bpftime_maps_dup(fd, -1));
        release(fd);
        assert_eq!(bpftime_is_epoll_handler(ep), 1);
        let mut ev: [Event; 4] = zeroed();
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
        bpftime_local_epoll_on_fd_close(registered);
        assert_eq!(bpftime_maps_dup(other, registered), registered);
        submit(other);
        assert_eq!(poll(&mut ev), 0);
        bpftime_local_epoll_on_fd_close(ep);
        assert_eq!(bpftime_maps_dup(other, ep), ep);
        assert_eq!(
            (bpftime_is_epoll_handler(ep), bpftime_is_ringbuf_map(ep)),
            (0, 1)
        );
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
            assert_eq!(bpftime_is_ringbuf_map(ep), 1);
            release(ep);
            assert_eq!(bpftime_is_epoll_handler(ep), 0);
            assert_eq!(bpftime_epoll_create_at(ep), ep);
            assert!(bpftime_local_epoll_close(ep));
        }
        release(other);
    })
}
#[test]
fn kernel_ready_after_64() {
    session(|| unsafe {
        let eps: Vec<_> = (0..70).map(|_| create()).collect();
        let ep = eps[69];
        assert_eq!(
            (
                bpftime_is_epoll_handler(eps[0]),
                bpftime_is_epoll_handler(ep)
            ),
            (1, 1)
        );
        let fd = check(eventfd(1, CLOEXEC));
        let mut ev = Event {
            events: 1,
            data: fd as u64,
        };
        assert_eq!(ctl(ep, fd, &mut ev), 0);
        ev = zeroed();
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
            assert_eq!(bpftime_is_epoll_handler(ep), 1);
            let mut ev = zeroed();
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
                    sender.join().unwrap()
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
        let rc = unsafe { fd::close_handle(TARGET.load(Relaxed)) };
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
            assert_eq!(bpftime_is_epoll_handler(ep), 1);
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
            sender.join().unwrap();
            assert_eq!(TARGET.load(Relaxed), -1);
            assert_eq!((bpftime_is_epoll_handler(ep), fcntl(ep, 1)), (0, -1));
        }
    })
}
