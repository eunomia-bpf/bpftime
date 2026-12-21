// SPDX-License-Identifier: MIT
extern crate std;

use super::*;
use crate::syscall_table::*;
use std::{
    cell::{Cell, RefCell},
    ffi::CString,
    format,
    string::ToString,
    thread,
    vec::Vec,
};

include!("../../base_attach_impl/test/callbacks.rs");
fn event(name: &str) -> Probe {
    let id = synthetic(name);
    assert!(id > 0);
    parse(&id.to_string()).unwrap()
}

#[test]
fn resolve_tracepoints_and_probes() {
    let number = |name: &str| {
        include_str!(concat!(env!("OUT_DIR"), "/syscall_id_list.h"))
            .lines()
            .filter_map(|line| line.split_once(' '))
            .find(|(key, _)| *key == name)
            .unwrap()
            .1
            .parse::<i32>()
            .unwrap()
    };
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
        let path = CString::new(format!("/sys/kernel/tracing/events/{name}/id")).unwrap();
        let id = read_id(&path, tracefs_available()).unwrap();
        let p = parse(&id.to_string()).unwrap();
        assert_eq!((p.nr, p.enter, p.event), (nr, enter, kind));
    }
    for (name, abi) in [
        ("do_mmap", 1),
        ("do_munmap", 2),
        ("__sys_connect", 3),
        ("__sys_accept4", 4),
    ] {
        let p = parse(name).unwrap();
        let call = name.rsplit('_').next().unwrap();
        let nr = number(call);
        assert_eq!((p.nr, p.abi), (nr, abi));
    }
    for bad in ["", "not-a-tracepoint", "123suffix"] {
        assert!(matches!(parse(bad), Err(-22)));
    }
}

fn trace<R, F: Fn(usize, &[u8]) -> R>(callback: &F) -> Trace {
    unsafe extern "C" fn run<R, F: Fn(usize, &[u8]) -> R>(
        data: Addr,
        i: usize,
        ctx: Addr,
        len: usize,
    ) {
        let f = &*data.cast::<F>();
        f(i, core::slice::from_raw_parts(ctx.cast(), len));
    }
    unsafe extern "C" fn store(_: Addr, _: usize, _: Addr) {}
    Trace {
        callbacks: core::ptr::from_ref(callback).cast_mut().cast(),
        orig: AtomicPtr::new(null_mut()),
        store,
        run: run::<R, F>,
        slots: unsafe { core::mem::zeroed() },
    }
}

fn attach(t: &Trace, kind: i32, p: Probe) -> i32 {
    let id = bpftime_trace_attach(t, kind, Some(&p), null_mut());
    assert!(id > 0);
    id
}

fn detach(t: &Trace, id: i32) {
    let ptr = core::ptr::from_ref(t).cast_mut().cast();
    assert_eq!(unsafe { bpftime_trace_detach(ptr, id) }, 0);
}

fn words(bytes: &[u8]) -> Vec<i64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&b| i64::from_ne_bytes(b))
        .collect()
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
    let [all, r, w, exit] = [
        event("raw_syscalls/sys_enter"),
        read,
        write,
        event("syscalls/sys_exit_read"),
    ]
    .map(|p| attach(&t, 2, p));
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
        let p = parse(name).unwrap();
        let frames = RefCell::new(Vec::new());
        let record = |i, b: &[u8]| frames.borrow_mut().push((i, b.len(), words(b)));
        let t = trace(&record);
        let ids = [8, 9].map(|kind| attach(&t, kind, p));
        let numbers = [p.nr, ACCEPT];
        let calls = &numbers[..if p.abi == 4 && ACCEPT >= 0 { 2 } else { 1 }];
        let mut originals = 0;
        for (i, &nr) in calls.iter().enumerate() {
            let result = t.dispatch(&call(nr), || {
                originals += 1;
                originals
            });
            assert_eq!(result, i as i64 + 1);
            assert_eq!(originals, result);
            let frames = frames.take();
            assert_eq!(frames.len(), 2);
            for (i, (slot, size, _)) in frames.iter().enumerate() {
                assert_eq!((*slot, *size), (i, len * 8));
            }
            let r = &frames[0].2;
            assert_eq!(frames[1].2[rv], result);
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
        for id in ids {
            detach(&t, id);
        }
        for &nr in calls {
            t.dispatch(&call(nr), || 0);
        }
        assert!(frames.take().is_empty());
    }
}

#[test]
fn lifecycle_contexts_and_errno() {
    let events = RefCell::new(Vec::new());
    let record = |i, b: &[u8]| {
        events.borrow_mut().push((i, b.to_vec()));
        unsafe {
            *__errno_location() = 5;
        }
    };
    let t = trace(&record);
    let ids = [1, 2, 3].map(|event| attach(&t, 2, Probe { event, ..DEFAULT }));
    assert_eq!(t.dispatch(&call(CLONE), || 123), 123);
    bpftime_trace_process(&t, true);
    bpftime_trace_process(&t, false);
    for nr in [EXIT, EXIT_GROUP] {
        unsafe {
            *__errno_location() = 16;
        }
        t.dispatch(&call(nr), || 0);
        assert_eq!(unsafe { *__errno_location() }, 16);
    }
    let events = events.take();
    let sizes: Vec<_> = events.iter().map(|(i, b)| (*i, b.len())).collect();
    assert_eq!(sizes, [(0, 48), (1, 8), (2, 8), (2, 8), (2, 8)]);
    let fork = &events[0].1;
    assert!(tid() > 0);
    assert_eq!(fork[24..28], tid().to_ne_bytes());
    assert_eq!(fork[44..48], 123i32.to_ne_bytes());
    for id in ids {
        detach(&t, id);
    }
}

#[test]
fn overrides_and_failed_exit_preserve_errno() {
    for phase in [Some(true), Some(false), None] {
        let calls = RefCell::new(Vec::new());
        let original = Cell::new(0);
        let record = |index, _: &[u8]| unsafe {
            calls.borrow_mut().push(index);
            *__errno_location() = 5;
            if phase.is_some() {
                let cb = &(*state()).override_cb;
                cb.set.unwrap()(cb.data, 0, 42);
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
        unsafe {
            *__errno_location() = 16;
        }
        let result = t.dispatch(&call(probe.nr), || {
            original.set(original.get() + 1);
            1
        });
        assert_eq!(unsafe { *__errno_location() }, 16);
        assert_eq!(result, phase.map_or(1, |_| 42));
        assert_eq!(original.get(), i32::from(phase != Some(true)));
        let expected: &[usize] = if phase.is_some() { &[0] } else { &[0, 1] };
        assert_eq!(calls.take(), expected);
        assert!(unsafe { (*state()).override_cb.set.is_none() });
    }
}

#[test]
fn reentry_detach_and_trampoline_teardown() {
    use core::sync::atomic::AtomicI64;
    static CALLS: AtomicI64 = AtomicI64::new(0);
    extern "C" fn original(
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
    ) -> i64 {
        CALLS.fetch_add(1, Relaxed) + 1
    }
    let dispatch = || _bpftime__syscall_dispatcher(11, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    let nested = RefCell::new(Vec::new());
    let id = Cell::new(0);
    let record = |_, _: &[u8]| {
        let n = dispatch();
        nested.borrow_mut().push(n);
        if n == 3 {
            let key = id.get();
            thread::spawn(move || unsafe { detach(&*CURRENT.load(Acquire), key) })
                .join()
                .unwrap();
        }
    };
    assert!(CURRENT.load(Acquire).is_null());
    let mut t = trace(&record);
    id.set(attach(&t, 2, DEFAULT));
    t.orig.store(original as *mut (), Release);
    unsafe {
        bpftime_trace_set_global(&mut t);
    }
    assert_eq!(CURRENT.load(Acquire), &raw mut t);
    assert_eq!(dispatch(), 2);
    assert_eq!(CALLS.load(Relaxed), 2);
    assert_eq!(*nested.borrow(), [1]);
    assert_eq!(dispatch(), 4);
    assert_eq!(dispatch(), 5);
    assert_eq!(nested.take(), [1, 3]);
    bpftime_trace_end();
    assert!(CURRENT.load(Acquire).is_null());
    assert_eq!(dispatch(), 6);
    assert_eq!(CALLS.load(Relaxed), 6);
    ORIGINAL.store(null_mut(), Release);
    assert_eq!(dispatch(), -38);
}
