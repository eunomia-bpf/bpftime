// SPDX-License-Identifier: MIT
extern crate std;

use super::*;
use crate::{parse, read_id, synthetic, tracefs_available, Probe, DEFAULT};
use bpftime_runtime::linux::syscalls;
use bpftime_runtime::sys::abi::{SYS_ACCEPT, SYS_CLONE, SYS_EXIT, SYS_EXIT_GROUP};
const ACCEPT: i32 = SYS_ACCEPT as i32;
const CLONE: i32 = SYS_CLONE as i32;
const EXIT: i32 = SYS_EXIT as i32;
const EXIT_GROUP: i32 = SYS_EXIT_GROUP as i32;
use core::cell::Cell;
use std::{cell::RefCell, ffi::CString, format, string::ToString, thread, vec::Vec};

fn event(name: &str) -> Probe {
    let id = synthetic(name);
    assert!(id > 0);
    parse(&id.to_string()).expect("event")
}

#[test]
fn resolve_tracepoints_and_probes() {
    let number = |name: &str| syscalls().find(|&(k, _)| k == name).expect("syscall").1;
    let read = number("read");
    for (name, nr, enter, kind) in [
        ("raw_syscalls/sys_enter", -1, true, 0),
        ("raw_syscalls/sys_exit", -1, false, 0),
        ("syscalls/sys_enter_read", read, true, 0),
        ("syscalls/sys_exit_read", read, false, 0),
        ("syscalls/sys_enter_write", number("write"), true, 0),
        ("sched/sched_process_fork", -1, true, 1),
        ("sched/sched_process_exec", -1, true, 2),
        ("sched/sched_process_exit", -1, true, 3),
    ] {
        if kind == 0 {
            let p = event(name);
            assert_eq!((p.nr, p.enter), (nr, enter));
        }
        let path = CString::new(format!("/sys/kernel/tracing/events/{name}/id")).expect("path");
        let id = read_id(&path, tracefs_available()).expect("read");
        let p = parse(&id.to_string()).expect("event");
        assert_eq!((p.nr, p.enter, p.event), (nr, enter, kind));
    }
    for (name, abi) in [
        ("do_mmap", 1),
        ("do_munmap", 2),
        ("__sys_connect", 3),
        ("__sys_accept4", 4),
    ] {
        let p = parse(name).expect("event");
        let call = name.rsplit('_').next().expect("name");
        assert_eq!((p.nr, p.abi), (number(call), abi));
    }
    let bad = ["", "not-a-tracepoint", "123suffix"];
    assert!(bad.into_iter().all(|s| matches!(parse(s), Err(-22))));
}

static WRITER_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
struct Fixture<'a, F> {
    trace: Trace,
    next: Cell<usize>,
    links: std::boxed::Box<[(usize, &'a F)]>,
    _lock: std::sync::MutexGuard<'static, ()>,
}
impl<F> core::ops::Deref for Fixture<'_, F> {
    type Target = Trace;
    fn deref(&self) -> &Trace {
        &self.trace
    }
}
fn trace<R, F: Fn(usize, &[u8]) -> R>(callback: &F) -> Fixture<'_, F> {
    let _lock = WRITER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Fixture {
        trace: Trace(linux::SlotTable::empty()),
        next: Cell::new(0),
        links: (0..=CAPACITY).map(|idx| (idx, callback)).collect(),
        _lock,
    }
}
fn attach<R, F: Fn(usize, &[u8]) -> R>(t: &Fixture<'_, F>, kind: i32, p: Probe) -> i32 {
    fn run<R, F: Fn(usize, &[u8]) -> R>(data: usize, buf: &mut [u8]) -> Result<u64, i32> {
        let (index, callback) = unsafe { *(data as *const (usize, &F)) };
        callback(index, buf);
        Ok(0)
    }
    let index = t.next.get();
    t.next.set(index + 1);
    let data = core::ptr::from_ref(&t.links[index]) as usize;
    let id = t.attach(kind, p, Callback::Fn(run::<R, F>, data));
    assert!(id > 0);
    id
}

// Each fixture owns a separate table, as the context writer does in production.
fn detach(t: &Trace, id: i32) {
    assert_eq!(t.detach(id), 0);
}

fn words(bytes: &[u8]) -> Vec<i64> {
    let (words, rest) = bytes.as_chunks::<8>();
    assert!(rest.is_empty());
    words.iter().copied().map(i64::from_ne_bytes).collect()
}

fn call(nr: i32) -> [i64; 10] {
    let nr = i64::from(nr);
    [nr, 7, 0x2000, 16, 0x80000, -1, 0, 0xabc, 0xdef, 0x123]
}

#[test]
fn global_and_filtered_dispatch() {
    let seen = RefCell::new(Vec::new());
    let record = |i, bytes: &[u8]| seen.borrow_mut().push((i, words(bytes)));
    let t = trace(&record);
    let read = event("syscalls/sys_enter_read");
    let write = event("syscalls/sys_enter_write");
    let all = event("raw_syscalls/sys_enter");
    let exit = event("syscalls/sys_exit_read");
    let [all, r, w, exit] = [all, read, write, exit].map(|p| attach(&t, 2, p));
    let check = |nr, expected: &[usize]| {
        assert_eq!(t.dispatch(&call(nr), || 42), 42);
        let entries = seen.take();
        assert_eq!(entries.iter().map(|e| e.0).collect::<Vec<_>>(), expected);
        for (i, b) in entries {
            assert_eq!(b.len(), if i == 3 { 3 } else { 8 });
            assert_eq!(b[1], nr as i64);
            assert_eq!(b[2], if i == 3 { 42 } else { 7 });
        }
    };
    check(read.nr, &[1, 0, 3]);
    check(write.nr, &[2, 0]);
    check(CLONE, &[0]);
    detach(&t, all);
    check(CLONE, &[]);
    check(read.nr, &[1, 3]);
    detach(&t, r);
    detach(&t, exit);
    check(read.nr, &[]);
    check(write.nr, &[2]);
    detach(&t, w);
    check(write.nr, &[]);
}

#[test]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn direct_arguments_and_accept_alias() {
    #[cfg(target_arch = "x86_64")]
    let (args, rv, len) = ([14, 13, 12, 11, 9], 10, 21);
    #[cfg(target_arch = "aarch64")]
    let (args, rv, len) = ([0, 1, 2, 3, 4], 0, 34);
    for name in ["do_mmap", "__sys_connect", "__sys_accept4"] {
        let p = parse(name).expect("event");
        let frames = RefCell::new(Vec::new());
        let record = |i, b: &[u8]| frames.borrow_mut().push((i, words(b)));
        let t = trace(&record);
        let ids = [8, 9].map(|kind| attach(&t, kind, p));
        let calls = &[p.nr, ACCEPT][..if p.abi == 4 && ACCEPT >= 0 { 2 } else { 1 }];
        let mut originals = 0;
        for (i, &nr) in calls.iter().enumerate() {
            let result = t.dispatch(&call(nr), || {
                originals += 1;
                originals
            });
            assert_eq!((result, originals), (i as i64 + 1, result));
            let frames = frames.take();
            let [(enter, r), (exit, ret)] = frames.as_array::<2>().expect("frames");
            assert_eq!((*enter, *exit), (0, 1));
            assert_eq!((r.len(), ret.len()), (len, len));
            assert_eq!(ret[rv], result);
            let values = args.map(|i| r[i]);
            if p.abi == 1 {
                assert_eq!(values, [0, 7, 0x2000, 16, 0x80000]);
                #[cfg(target_arch = "x86_64")]
                assert_eq!([r[16], r[19], r[4]], [0xabc, 0xdef, 0x123]);
            } else {
                assert_eq!(values[..3], [7, 0x2000, 16]);
                let flags = p.abi == 4 && nr != ACCEPT;
                assert_eq!(values[3], if flags { 0x80000 } else { 0 });
            }
        }
        ids.into_iter().for_each(|id| detach(&t, id));
        calls.iter().for_each(|&nr| _ = t.dispatch(&call(nr), || 0));
        assert!(frames.take().is_empty());
    }
}

#[test]
fn lifecycle_contexts_and_errno() {
    let errno = bpftime_runtime::errno_slot();
    let events = RefCell::new(Vec::new());
    let record = |i, b: &[u8]| {
        events.borrow_mut().push((i, b.to_vec()));
        errno.set(5);
    };
    let t = trace(&record);
    let ids = [1, 2, 3].map(|event| attach(&t, 2, Probe { event, ..DEFAULT }));
    assert_eq!(t.dispatch(&call(CLONE), || 123), 123);
    t.lifecycle(EXEC_EVENT);
    t.lifecycle(EXIT_EVENT);
    for nr in [EXIT, EXIT_GROUP] {
        errno.set(16);
        t.dispatch(&call(nr), || 0);
        assert_eq!(errno.get(), 16);
    }
    let events = events.take();
    let sizes: Vec<_> = events.iter().map(|(i, b)| (*i, b.len())).collect();
    assert_eq!(sizes, [(0, 48), (1, 8), (2, 8), (2, 8), (2, 8)]);
    let fork = &events[0].1;
    assert!(tid() > 0);
    assert_eq!(fork[24..28], tid().to_ne_bytes());
    assert_eq!(fork[44..48], 123i32.to_ne_bytes());
    ids.into_iter().for_each(|id| detach(&t, id));
}

#[test]
fn overrides_and_failed_exit_preserve_errno() {
    let errno = bpftime_runtime::errno_slot();
    for phase in [Some(true), Some(false), None] {
        let calls = RefCell::new(Vec::new());
        let mut originals = 0;
        let record = |index, _: &[u8]| {
            calls.borrow_mut().push(index);
            errno.set(5);
            if phase.is_some() {
                let rc = bpftime_runtime::set_override(42);
                if rc != 0 {
                    return rc;
                }
            } else if index == 0 {
                return -5;
            }
            0
        };
        let t = trace(&record);
        let mut probe = event("syscalls/sys_exit_read");
        probe.enter = phase.unwrap_or(false);
        attach(&t, 2, probe);
        if phase.is_none() {
            attach(&t, 2, event("raw_syscalls/sys_exit"));
        }
        errno.set(16);
        let result = t.dispatch(&call(probe.nr), || {
            originals += 1;
            1
        });
        assert_eq!((errno.get(), result), (16, phase.map_or(1, |_| 42)));
        assert_eq!(originals, i32::from(phase != Some(true)));
        let expected: &[usize] = if phase.is_some() { &[0] } else { &[0, 1] };
        assert_eq!(calls.take(), expected);
        assert_eq!(bpftime_runtime::set_override(1), -22);
    }
}

#[test]
fn detach_reports_busy_while_callback_is_pinned() {
    use std::sync::mpsc;
    let (entered, start) = mpsc::sync_channel(0);
    let (checked, release) = mpsc::sync_channel(0);
    let record = |_, _: &[u8]| {
        entered.send(()).expect("send");
        release.recv().expect("recv");
    };
    let t = trace(&record);
    let id = attach(&t, 2, DEFAULT);
    let slots = &t.trace;
    thread::scope(|scope| {
        scope.spawn(move || {
            start.recv().expect("recv");
            assert_eq!(slots.detach(id), -linux::EBUSY);
            checked.send(()).expect("send");
        });
        t.dispatch(&call(11), || 0);
    });
    let ids: Vec<_> = (1..CAPACITY).map(|_| attach(&t, 2, DEFAULT)).collect();
    assert_eq!(t.detach(id), 0);
    assert_eq!(t.detach(id), -linux::ENOENT);
    let next = attach(&t, 2, DEFAULT);
    assert_eq!((next - id) as usize, CAPACITY);
    assert_eq!(t.detach(id), -linux::ENOENT);
    fn extra(_: usize, _: &mut [u8]) -> Result<u64, i32> {
        Ok(0)
    }
    assert_eq!(t.attach(2, DEFAULT, Callback::Fn(extra, 0)), -linux::ENOSPC);
    ids.into_iter().for_each(|id| detach(&t, id));
    detach(&t, next);
}

#[test]
fn reentry_detach_and_trampoline_teardown() {
    use core::sync::atomic::AtomicI64;
    static CALLS: AtomicI64 = AtomicI64::new(0);
    syscall_entry! {
        original(_call) { CALLS.fetch_add(1, Relaxed) + 1 }
    }
    let mut hook: Hook = Some(original);
    install_syscall_hook(&mut hook);
    let dispatch = || hook.expect("hook")(11, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    let nested = RefCell::new(Vec::new());
    let id = Cell::new(0);
    let record = |_, _: &[u8]| {
        let count = dispatch();
        nested.borrow_mut().push(count);
        if count == 3 {
            let key = id.get();
            let check = move || assert_eq!(INSTANCE.detach(key), -linux::EBUSY);
            check();
            thread::spawn(check).join().expect("join");
        }
    };
    let _lock = WRITER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(!ACTIVE.load(Acquire));
    fn make_cb<F: Fn(usize, &[u8])>(cb: &F) -> Callback {
        fn run<F: Fn(usize, &[u8])>(data: usize, buf: &mut [u8]) -> Result<u64, i32> {
            let func = unsafe { &*(data as *const F) };
            func(0, buf);
            Ok(0)
        }
        Callback::Fn(run::<F>, core::ptr::from_ref(cb) as usize)
    }
    let link_id = INSTANCE.attach(2, DEFAULT, make_cb(&record));
    assert!(link_id > 0);
    id.set(link_id);
    bpftime_trace_start();
    assert!(ACTIVE.load(Acquire));
    assert_eq!((dispatch(), CALLS.load(Relaxed)), (2, 2));
    assert_eq!(*nested.borrow(), [1]);
    assert_eq!(dispatch(), 4);
    detach(&INSTANCE, id.get());
    assert_eq!(dispatch(), 5);
    assert_eq!(nested.take(), [1, 3]);
    bpftime_trace_end();
    assert!(!ACTIVE.load(Acquire));
    assert_eq!((dispatch(), CALLS.load(Relaxed)), (6, 6));
    ORIGINAL.store(None);
    assert_eq!(dispatch(), -38);
}
