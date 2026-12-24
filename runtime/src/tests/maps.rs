// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Map contracts through the runtime ABI. Each test owns its descriptor table.
#![allow(clippy::unwrap_used)]
extern crate std;
use super::{dispatch::*, stack_trace};
use crate::{
    shm::segment,
    sys::*,
    tests::{attr, parallel, retry_busy},
    *,
};
use core::{
    ffi::{c_void, CStr},
    ptr::{null, null_mut},
    sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed},
};
use stack_trace::{fill, remove};
use std::{
    format, process,
    sync::{Barrier, Mutex},
    thread,
    time::{Duration, Instant},
    vec,
    vec::Vec,
};

const ANY: u64 = 0;
const NOEXIST: u64 = 1;
const EXIST: u64 = 2;
const FD: i32 = 7;
const SMALL: &[(&str, &str)] = &[
    ("BPFTIME_SHM_MEMORY_MB", "4"),
    ("BPFTIME_MAX_FD_COUNT", "128"),
];

// The descriptor table, configuration and skip counters are process-global.
// Re-exec just this case without mutating a threaded parent's environment.
fn in_shm(run: impl FnOnce()) {
    in_segment(&[], run);
}
fn in_segment(vars: &[(&str, &str)], run: impl FnOnce()) {
    let Some(mut cmd) = crate::tests::reexec() else {
        unsafe {
            bpftime_initialize_global_shm(0);
            assert!(bpftime_global_shm_is_initialized());
            run();
            return bpftime_destroy_global_shm();
        }
    };
    // Avoid exhausting /dev/shm with parallel 16 MiB segments.
    static SEGMENT: Mutex<()> = Mutex::new(());
    let _guard = SEGMENT.lock().unwrap_or_else(|e| e.into_inner());
    let name = format!("bpftime-maps-{}", process::id());
    let status = cmd
        .env("BPFTIME_GLOBAL_SHM_NAME", &name)
        .env("BPFTIME_SHM_MEMORY_MB", "16")
        .envs(vars.iter().copied())
        .stdout(process::Stdio::null())
        .status()
        .unwrap();
    let _ = std::fs::remove_file(format!("/dev/shm/{name}"));
    assert!(status.success(), "{status}");
}
fn create(fd: i32, a: MapAttr) {
    assert_eq!(unsafe { bpftime_maps_create(fd, c"map".as_ptr(), a) }, fd);
}
fn ptr<T: ?Sized>(x: &T) -> *const u8 {
    core::ptr::from_ref(x).cast()
}
fn out<T: ?Sized>(x: &mut T) -> *mut u8 {
    core::ptr::from_mut(x).cast()
}
unsafe fn put<K, V: ?Sized>(fd: i32, k: &K, v: &V, f: u64, sys: bool) -> i64 {
    unsafe { bpftime_map_update_elem_with_origin(fd, ptr(k), ptr(v), f, sys) }
}
unsafe fn lookup<K>(fd: i32, k: &K, sys: bool) -> *const u8 {
    unsafe { bpftime_map_lookup_elem_with_origin(fd, ptr(k), sys) }
}
unsafe fn take<K, V: ?Sized>(key: &K, value: &mut V) -> i64 {
    unsafe { bpftime_map_apply(FD, 3, ptr(key), out(value), 0, true) }
}
unsafe fn delete<K>(fd: i32, k: &K, sys: bool) -> i64 {
    unsafe { bpftime_map_delete_elem_with_origin(fd, ptr(k), sys) }
}
unsafe fn read<T: Copy + Default>(p: *const u8) -> T {
    assert!(!p.is_null());
    let mut value = T::default();
    unsafe { atomic_load_bytes(p, out(&mut value), size_of::<T>()) };
    value
}
fn preserves_errno<T>(f: impl FnOnce() -> T) -> T {
    unsafe {
        *errno().cast_mut() = 33; // EDOM
        let result = f();
        assert_eq!(*errno(), 33);
        result
    }
}

// Each row owns its maps until the next row reuses the descriptors.
fn with_maps(maps: &[(i32, MapAttr)], run: impl FnOnce()) {
    maps.iter().for_each(|&(fd, a)| create(fd, a));
    run();
    maps.iter()
        .rev()
        .for_each(|&(fd, _)| unsafe { bpftime_close(fd) });
}

fixture! { in_shm, helper_errors_and_fd_truncation, || unsafe {
    create(1401, attr(LRU_HASH, 4, 8, 2));
    create(1404, attr(ARRAY, 4, 8, 1));
    let value = 0x1122334455667788u64;
    let update = |m, k: &u32, f| map_update_elem(m, ptr(k) as u64, ptr(&value) as u64, f, 0) as i64;
    let remove = |m, k: &u32| map_delete_elem(m, ptr(k) as u64, 0, 0, 0) as i64;
    let get = |m| map_lookup_elem(m, ptr(&0u32) as u64, 0, 0, 0);
    for (k, f, rc) in [(7, ANY, 0), (7, NOEXIST, -EEXIST), (8, EXIST, -ENOENT)] {
        assert_eq!(update(1401, &k, f), rc);
    }
    assert_eq!((remove(1401, &8), remove(1401, &7)), (-ENOENT, 0));
    assert_eq!(update(1404, &0, ANY), 0);
    assert_ne!(get(1404), 0);
    for hi in [1, u32::MAX as u64] {
        let bogus = hi << 32 | 1404;
        assert_eq!(get(bogus), 0);
        assert!(update(bogus, &0, ANY) < 0 && remove(bogus, &0) < 0);
    }
    assert_eq!(read::<u64>(get(1404) as _), value);
}}

fixture! { in_shm, per_cpu_helper_and_delete_bounds, || unsafe {
    assert_eq!(helper_entries(2).iter().filter(|e| e.id == 195).count(), 1);
    let n = bpftime_possible_cpus() as usize;
    let values: Vec<_> = (0..n as u64).map(|i| 0x1000 + i).collect();
    let populate = || assert_eq!(put(FD, &0, &values[..], ANY, true), 0);
    let get = |k: &u32, i| map_lookup_percpu_elem(FD as u64, ptr(k) as u64, i, 0, 0);
    for ty in [PERCPU_ARRAY, PERCPU_HASH, LRU_PERCPU_HASH, ARRAY, HASH, LRU_HASH] {
        with_maps(&[(FD, attr(ty, 4, 8, 2))], || {
            populate();
            for (i, &v) in values.iter().enumerate() {
                let p = get(&0, i as u64);
                assert_eq!(p != 0, matches!(ty, PERCPU_ARRAY | PERCPU_HASH | LRU_PERCPU_HASH));
                if p != 0 { assert_eq!(read::<u64>(p as _), v) }
            }
            assert_eq!((get(&0, n as u64), get(&3, 0)), (0, 0));
        });
    }
    create(FD, attr(PERCPU_HASH, 4, 8, 16));
    populate();
    let mut buf = vec![0xdeadbeefcafeu64; n + 1];
    assert_eq!(take(&0, &mut buf[..]), 0);
    assert_eq!((&buf[..n], buf[n]), (&values[..], 0xdeadbeefcafe));
    assert!(crate::map::hash::lookup(map_slab(FD).unwrap().payload(), ptr(&0), null_mut(), false).is_null());
}}

fixture! { in_shm, access_flags_depend_on_origin, || unsafe {
    let (k, mut v) = (1u32, 0x1234u64);
    for ty in [HASH, LRU_HASH, QUEUE] {
        let a = attr(ty, if ty == QUEUE { 0 } else { 4 }, 8, 8);
        let pair = [(1, MapAttr { flags: 8, ..a }), (2, MapAttr { flags: 16, ..a })];
        with_maps(&pair, || {
            if ty == QUEUE {
                for (fd, op, sys, rc) in [
                    (1, 5, false, 0), (1, 5, true, -EPERM), (1, 6, true, 0), (1, 7, false, 0),
                    (2, 5, true, 0), (2, 6, true, -EPERM), (2, 7, false, 0),
                ] {
                    let call = || bpftime_map_apply(fd, op, null(), out(&mut v), ANY, sys);
                    assert_eq!(preserves_errno(call), rc);
                }
                return;
            }
            let update = |fd| bpftime_map_update_elem(fd, ptr(&k), ptr(&v), ANY);
            assert_eq!(put(1, &k, &v, ANY, false), 0);
            assert!(!bpftime_map_lookup_elem(1, ptr(&k)).is_null());
            preserves_errno(|| assert_eq!([update(1), delete(1, &k, true)], [-EPERM; 2]));
            assert_eq!((delete(1, &k, false), update(2)), (0, 0));
            assert!(!lookup(2, &k, false).is_null());
            preserves_errno(|| {
                let mut err = 0;
                assert!(bpftime_map_lookup_elem(2, ptr(&k)).is_null());
                assert!(bpftime_map_lookup(2, ptr(&k), &mut err).is_null());
                assert_eq!([err, next_key(2, null(), out(&mut 0u32))], [-EPERM as i32; 2]);
            });
            assert_eq!(delete(2, &k, false), 0);
        });
    }
}}

// Stop background readers even when the foreground assertion fails.
fn race(n: usize, work: impl Fn(usize) + Sync, foreground: impl FnOnce()) {
    let ready = Barrier::new(n + 1);
    let stop = AtomicBool::new(false);
    thread::scope(|s| {
        for i in 0..n {
            let (ready, stop, work) = (&ready, &stop, &work);
            s.spawn(move || {
                ready.wait();
                while !stop.load(Relaxed) {
                    work(i)
                }
            });
        }
        ready.wait();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(foreground));
        stop.store(true, Relaxed);
        result.unwrap_or_else(|e| std::panic::resume_unwind(e))
    });
}

fixture! { in_shm, live_map_inputs_during_updates, || unsafe {
    // A lookup must select its bucket and compare the slot from the same key snapshot.
    for (ty, width, keys) in [
        (HASH, 4, [[0, 0], [u32::MAX, 0]]),
        (LPM_TRIE, 8, [[32, 0], [32, u32::MAX]]),
    ] {
        with_maps(&[(1, attr(ARRAY, 4, width, 1)), (FD, attr(ty, width, 4, 16))], || {
            assert_eq!(put(1, &0, &keys[0], ANY, false), 0);
            let key = lookup(1, &0, false);
            assert!(!key.is_null());
            let data = key.add(width as usize - 4);
            for k in keys { assert_eq!(put(FD, &k, &0, ANY, false), 0) }
            let flip = |_| {
                let p = lookup(1, &0, false).cast_mut().add(width as usize - 4);
                AtomicU32::from_ptr(p.cast()).store(u32::MAX,Release);
                AtomicU32::from_ptr(p.cast()).store(0,Release);
            };
            race(1, flip, || for _ in 0..1000 {
                assert_eq!(bpftime_map_update_elem(FD, key, data, EXIST), 0);
                assert!(matches!(read::<u32>(bpftime_map_lookup_elem(FD, key)), 0 | u32::MAX));
                let mut next = [0u32; 2];
                let rc = next_key(FD, key, out(&mut next));
                assert!(rc == -ENOENT as i32 || (ty == HASH && rc == 0 && keys.contains(&next)));
                assert_eq!(bpftime_map_delete_elem_with_origin(FD, key, false), 0);
                for k in keys {
                    if lookup(FD, &k, false).is_null() {
                        assert_eq!(put(FD, &k, &0, NOEXIST, false), 0);
                    }
                }
            });
        });
    }
}}

fixture! { in_shm, wide_map_inputs_and_outputs, || unsafe {
    for (ty, width) in [(HASH, 517usize), (LPM_TRIE, 260)] {
        create(FD, attr(ty, width as u32, 519, 4));
        let pairs = [0, 1].map(|byte| {
            let (mut key, mut value) = ([0xabu8; 517], [0x55u8; 519]);
            key[..4].copy_from_slice(&(((width - 4) * 8) as u32).to_ne_bytes());
            (key[width - 1], value[518]) = (byte, byte);
            assert_eq!(put(FD, &key, &value, NOEXIST, false), 0);
            (key, value)
        });
        let mut next = [0; 517];
        assert_eq!(next_key(FD, null(), out(&mut next)), 0);
        assert_eq!(&next[..width - 1], &pairs[1].0[..width - 1]);
        for (key, value) in pairs {
            let mut got = [0u8; 519];
            assert_eq!(map_lookup_copy(FD, ptr(&key), out(&mut got), got.len()), 0);
            assert_eq!(got, value);
            assert_eq!(delete(FD, &key, false), 0);
        }
        bpftime_close(FD);
    }
}}

fixture! { in_shm, nested_maps_reject_empty_ids_and_never_alias_recycled_slots, || unsafe {
    create(1, attr(ARRAY_OF_MAPS, 4, 4, 2));
    for k in [0, 2] { assert!(lookup(1, &k, true).is_null()) }
    assert_eq!(put(1, &0, &17, ANY, true), 0);
    for flags in [1, 2, 4, 1 << 32] {
        assert_eq!(preserves_errno(|| put(1, &0, &23, flags, true)), -EINVAL);
    }
    assert_eq!(read::<i32>(lookup(1, &0, true)), 17);
    create(FD, attr(HASH_OF_MAPS, 4, 4, 4));
    let set = |k: i32, id: i32| assert_eq!(put(FD, &k, &id, ANY, true), 0);
    preserves_errno(|| {
        assert!(lookup(FD, &7, true).is_null());
        set(7, 0);
        assert!(lookup(FD, &7, true).is_null());
    });
    set(7, 17);
    assert_eq!(read::<i32>(lookup(FD, &7, true)), 17);
    assert_eq!(delete(FD, &7, true), 0);
    let ids = [0x01020304, 0x7f6e5d4c];
    set(1, ids[0]);
    let check = |_| assert!(ids.contains(&(lookup(FD, &1, false) as i32)));
    race(1, check, || for i in 0..200_000 { set(1, ids[i & 1]) });
    for sys in [false, true] {
        let a = 0x0a0a0a0a;
        set(1, a);
        let hit = AtomicBool::new(false);
        let check = |_| {
            let p = lookup(FD, &1, sys);
            if !p.is_null() {
                assert_eq!(if sys { read::<i32>(p) } else { p as i32 }, a);
                hit.store(true, Relaxed);
            }
        };
        race(1, check, || for _ in 0..200_000 {
            for (remove, insert, value) in [(1, 2, 0x0b0b0b0b), (2, 1, a)] {
                assert_eq!(delete(FD, &remove, true), 0);
                set(insert, value);
            }
        });
        assert!(hit.load(Relaxed));
    }
}}

fixture! { in_shm, bloom_live_array_value_during_updates, || unsafe {
    for size in [8, 519] {
        let filter = MapAttr { flags: 64, ..attr(BLOOM_FILTER, 0, size, 1024) }; // Fixed seed
        with_maps(&[(1, attr(ARRAY, 4, size, 1)), (FD, filter)], || {
            let live = bpftime_map_lookup_elem(1, ptr(&0u32));
            assert!(!live.is_null());
            let insert = || bpftime_map_update_elem(FD, null(), live, ANY);
            let peek = || bpftime_map_apply(FD, 6, null(), live.cast_mut(), ANY, true);
            // Only the final byte changes, including across hash blocks.
            let (zero, mut other) = ([0u8; 519], [0u8; 519]);
            other[size as usize - 1] = 1;
            let store = |v: &[u8]| assert_eq!(put(1, &0, v, ANY, false), 0);
            assert_eq!(insert(), 0);
            store(&other);
            assert_eq!((peek(), insert()), (-ENOENT, 0));
            let flip = |_| for v in [&zero, &other] { store(v) };
            race(1, flip, || for _ in 0..1000 { assert_eq!((peek(), insert()), (0, 0)) });
        });
    }
}}

fixture! { in_shm, bloom_validation_flags_and_distribution, || unsafe {
    let filter = |size, n, map_extra| MapAttr { map_extra, ..attr(BLOOM_FILTER, 0, size, n) };
    for (size, n, extra, rc) in [
        (0, 10, 5, -22), (4, 0, 5, -22), (4, 10, 0, FD), (4, 10, 16, -22), (4, 10, 5, FD),
    ] {
        assert_eq!(bpftime_maps_create(FD, c"filter".as_ptr(), filter(size, n, extra)), rc);
        if rc == FD { bpftime_close(FD) }
    }
    with_maps(&[(FD, filter(4, 100, 5))], || preserves_errno(|| {
        let op = |code, value, flags| bpftime_map_apply(FD, code, null(), value, flags, false);
        assert_eq!(op(6, out(&mut 42), ANY), -ENOENT);
        for mut x in [42, 123] {
            for code in [5, 6] { assert_eq!(op(code, out(&mut x), ANY), 0) }
        }
        assert_eq!(op(5, out(&mut 42), EXIST), -EINVAL);
        assert_eq!(op(6, null_mut(), ANY), -EINVAL);
        assert_eq!(op(7, out(&mut 42), ANY), -ENOTSUP);
        assert_eq!(bpftime_map_delete_elem_with_origin(FD, null(), false), -EOPNOTSUPP);
    }));
    // An odd multiplier permutes the input space so probes never overlap inserts.
    let sample = |i: u64| i.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(12345);
    for algo in [0, 1] {
        let mut bits = vec![0; 65536 / 8];
        let h = BloomFilter {
            nr_hashes: 5,
            seed: bloom_seed(), algo, bits: ShmSlice::new(bits.as_mut_ptr(), bits.len()),
        };
        let apply = |i, flags| h.apply(crate::sys::Input::new(ptr(&sample(i)),8), flags);
        for flags in [Some(ANY), None] {
            for i in 0..4000 { assert_eq!(apply(i, flags), 0) }
        }
        let mut hits = 0;
        for i in 4000..24000 {
            match apply(i, None) { 0 => hits += 1, rc => assert_eq!(rc, -ENOENT) }
        }
        let expected = (1.0 - (-20000.0f64 / 65536.0).exp()).powi(5);
        assert!(hits as f64 / 20000.0 <= 5.0 * expected, "algo {algo}: {hits}");
    }
}}

#[path = "maps/hash.rs"]
mod hash;
#[path = "maps/ring.rs"]
mod ring;
#[path = "maps/trie.rs"]
mod trie;

extern "C" {
    fn getpagesize() -> i32;
    fn sched_setaffinity(pid: i32, n: usize, set: *const u64) -> i32;
    fn sched_getaffinity(pid: i32, n: usize, set: *mut u64) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn munmap(p: *mut u8, len: usize) -> i32;
    fn fork() -> i32;
    fn _exit(status: i32) -> !;
    fn waitpid(pid: i32, status: *mut i32, flags: i32) -> i32;
    fn prctl(op: i32, ...) -> i32;
    fn signal(sig: i32, handler: usize) -> usize;
    fn raise(sig: i32) -> i32;
    fn alarm(seconds: u32) -> u32;
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
}

fn child(run: impl FnOnce()) -> i32 {
    unsafe {
        let pid = fork();
        assert!(pid >= 0);
        if pid == 0 {
            alarm(90);
            _exit(std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).is_err() as i32)
        }
        pid
    }
}
fn run_child(sig: i32, run: impl FnOnce()) {
    wait(child(run), sig);
}
fn wait(pid: i32, sig: i32) {
    let mut status = 0;
    while unsafe { waitpid(pid, &mut status, 0) } != pid {
        assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(4));
    }
    assert_eq!(status & !128, sig);
}

// A protected second page faults partway through the copy, with the write lock held.
unsafe fn kill_on_fault(run: impl FnOnce()) {
    run_child(9, || {
        unsafe { prctl(4, 0usize, 0usize, 0usize, 0usize) }; // PR_SET_DUMPABLE
        unsafe extern "C" fn kill_writer(_: i32) {
            unsafe { raise(9) };
        }
        unsafe { signal(11, kill_writer as *const () as usize) };
        run();
    });
}

unsafe fn fault(k: *const u8, erase: bool) {
    unsafe {
        kill_on_fault(|| {
            let page = getpagesize() as usize;
            let buf = mmap(null_mut(), page * 2, 3, 0x22, -1, 0);
            assert_ne!(buf as isize, -1);
            assert_eq!(mprotect(buf.add(page), page, 0), 0);
            bpftime_map_apply(FD, if erase { 3 } else { 1 }, k, buf, ANY, true);
        })
    };
}

unsafe fn next_key(fd: i32, k: *const u8, v: *mut u8) -> i32 {
    (unsafe { bpftime_map_apply(fd, 4, k, v, 0, true) }) as i32
}
unsafe fn keys(fd: i32, n: usize) -> Vec<u32> {
    let mut result = Vec::with_capacity(n);
    let step =
        |v: &[u32], k: &mut u32| unsafe { next_key(fd, v.last().map_or(null(), ptr), out(k)) };
    for _ in 0..n {
        let mut next = 0;
        assert_eq!(step(&result, &mut next), 0);
        result.push(next);
    }
    assert_eq!(step(&result, &mut 0), -ENOENT as i32);
    result
}

fixture! { in_shm, array_iteration_and_shared_tables, || unsafe {
    for (fd, ty) in [(1, HASH), (2, HASH), (3, ARRAY)] { create(fd, attr(ty, 4, 8, 1024)) }
    let entries = || [1, 3].into_iter().flat_map(|fd| (0..100u32).map(move |k| (fd, k)));
    let value = |k: u32| (k as u64) << 32 | 0xffffffff;
    for (fd, k) in entries() { assert_eq!(put(fd, &k, &value(k), ANY, false), 0) }
    let check = || {
        for (fd, k) in entries() { assert_eq!(read::<u64>(lookup(fd, &k, false)), value(k)) }
        keys(1, 100);
        assert!(keys(3, 1024).into_iter().eq(0..1024));
    };
    check();
    let mut next = 9;
    assert_eq!((next_key(3, ptr(&1024), out(&mut next)), next), (0, 0));
    run_child(0, || {
        bpftime_destroy_global_shm();
        bpftime_initialize_global_shm(1);
        bpftime_close(2);
        check();
        for fd in [1, 3] {
            for k in 0..100 { delete(fd, &k, false); }
            bpftime_close(fd);
        }
    });
    assert!(bpftime_next_live(0) < 0);
}}

fixture! { in_shm, colliding_names_and_duplicate_lifetime, || unsafe {
    let a = attr(HASH, 4, 8, 16);
    for (i, name) in [c"libc_malloc_cal", c"same", c""].into_iter().enumerate() {
        for fd in [1, 2].map(|n| n + 2 * i as i32) {
            assert_eq!(bpftime_maps_create(fd, name.as_ptr(), a), fd);
            assert_eq!(CStr::from_ptr(bpftime_handler_name(fd)), name);
            assert_eq!(put(fd, &1, &(99 + fd as u64), ANY, false), 0);
        }
    }
    let value = |fd| read::<u64>(lookup(fd, &1, false));
    for fd in 1..=6 { assert_eq!(value(fd), 99 + fd as u64) }
    assert_eq!(maps_dup(1, 7), 7);
    let first = bpftime_map_storage(1);
    assert_eq!(first, bpftime_map_storage(7));
    for (close, live, v) in [(1, 7, 100), (7, 2, 101)] {
        bpftime_close(close);
        assert_eq!(value(live), v);
    }
    for fd in 2..=6 { bpftime_close(fd) }
    create(1, a);
    assert_eq!(first, bpftime_map_storage(1));
}}

fixture! { in_shm, stack_collisions_reuse_and_recycling, || unsafe {
    let bucket = |a: &[u64], n| (stack_trace::hash_frames(a.len(), |i| a[i]) % n) as u32;
    let check = |h: &StackTraceMap, id, a: &[u64]| {
        let p = stack_trace::lookup(h, id);
        assert!(!p.is_null());
        assert_eq!(core::slice::from_raw_parts(p, a.len()), a);
    };
    create(FD, attr(STACK_TRACE, 4, 255 * 8, 1000));
    let h = stack_map(FD).unwrap();
    for a in [&[1, 2, 3, 4, 5][..], &[1, 2, 3]] {
        let id = bucket(a, 1000);
        assert_eq!(fill(&h, a, 0), id as i64);
        check(&h, id, a);
        for len in [3, 5] {
            let mut b = vec![17; len];
            assert!((1..=20000).any(|v| {
                b[0] = v;
                bucket(&b, 1000) == id
            }));
            let cases = [(0, -EEXIST, a), (512, id.into(), a), (1024, id.into(), &b)];
            for (flags, rc, expected) in cases {
                assert_eq!(fill(&h, &b, flags), rc);
                check(&h, id, expected);
            }
            assert_eq!([fill(&h, &b, 0), fill(&h, a, 1024)], [id as i64; 2]);
        }
        assert_eq!(remove(&h, id, null_mut()), 0);
        assert!(stack_trace::lookup(&h, id).is_null());
        assert_eq!(remove(&h, id, null_mut()), -ENOENT);
    }
    bpftime_close(FD);
    create(FD, attr(STACK_TRACE, 4, 64, 128));
    let mut used = std::collections::BTreeSet::new();
    let stacks = core::array::from_fn::<_, 8, _>(|i| {
        let mut stack = [1, 0x1000 + i as u64, 0x2000 + i as u64];
        while !used.insert(bucket(&stack, 128)) { stack[0] += 1 }
        stack
    });
    parallel(8, |i| {
        let h = stack_map(FD).unwrap();
        let a = &stacks[i as usize];
        let id = bucket(a, 128);
        for _ in 0..64 {
            assert_eq!(fill(&h, a, 1024), id as i64);
            check(&h, id, a);
            let mut buf = [u64::MAX; 8];
            assert_eq!(remove(&h, id, buf.as_mut_ptr()), 0);
            assert_eq!(&buf[..4], &[a[0], a[1], a[2], 0]);
        }
    });
    let h = stack_map(FD).unwrap();
    assert!((0..=128).all(|i| stack_trace::lookup(&h, i).is_null()));
    assert_eq!(remove(&h, 128, null_mut()), -ENOENT);
}}

#[cfg(map_fixtures)]
#[path = "maps/native.rs"]
mod native;

// Keep the program and its instruction buffer live until all executions finish.
fn program(name: &CStr, code: &mut [u64], run: impl FnOnce(&mut ProgState)) {
    unsafe {
        let mut p: ProgState = core::mem::zeroed();
        p.name = name.as_ptr();
        p.data = code.as_mut_ptr().cast();
        p.count = code.len();
        run(&mut p);
        bpftime_rs_prog_unload(&mut p, true);
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fixture! { in_shm, signal_load_with_live_program, || unsafe {
    let vm = (*bpftime_config()).vm_name.as_ptr();
    for backend in [null(), vm] {
        program(c"signal", &mut [0xb7 | (42 << 32), 0x95], |p| {
            bpftime_rs_prog_init(p, vm);
            assert_eq!(bpftime_rs_load(p, false, backend), 0);
            let shared = ptr(p) as usize;
            parallel(2, |writer| {
                let p = &*(shared as *const ProgState);
                let mut result = 0;
                if writer == 1 {
                    assert_eq!(rs_exec(p, null_mut(), 0, &mut result, true, null()), -ENOTSUP as i32);
                    assert_eq!(rs_load(core::ptr::from_ref(p).cast_mut(), true, null()), 0);
                    assert_eq!(rs_exec(p, null_mut(), 0, &mut result, true, null()), 0);
                } else {
                    for _ in 0..1024 {
                        assert_eq!(rs_exec(p, null_mut(), 0, &mut result, false, null()), 0);
                    }
                }
                assert_eq!(result, 42);
            });
        });
    }
}}

fixture! { in_shm, device_helpers_bypass_host_registration, || unsafe {
    let vm = (*bpftime_config()).vm_name.as_ptr();
    for (name, id, jit) in [
        (c"cuda__unreg", 503, false), (c"helper__rocm", 506, false), (c"helper__rocm", 506, true),
    ] {
        let mut code = [0xb7u64, id << 32 | 0x85, 0x95];
        program(name, &mut code, |p| {
            (p.cuda, p.rocm) = (id == 503, id == 506);
            bpftime_rs_prog_init(p, vm);
            assert_eq!(p.data.cast::<u64>().add(1).read() >> 32, id);
            assert_eq!(bpftime_rs_load(p, false, if jit { vm } else { null() }), 0);
            assert_eq!(bpftime_rs_load(p, true, null()), -ENOTSUP as i32);
            assert_eq!(bpftime_rs_exec(p, null_mut(), 0, &mut 0, false, null()), -EINVAL as i32);
        });
    }
}}

fixture! { in_shm, empty_arrays_reject_access, || unsafe {
    for (size, n) in [(0, 1), (1, 0)] {
        with_maps(&[(FD, attr(ARRAY, 4, size, n))], || {
            assert!(bpftime_get_array_map_raw_data(FD).is_null() && lookup(FD, &0, true).is_null());
            assert_eq!(put(FD, &0, &0u8, ANY, true), -EINVAL);
        });
    }
}}

fixture! { in_shm, retained_array_survives_fd_reuse, || unsafe {
    let a = attr(ARRAY, 4, 8, 2);
    create(FD, a);
    let retained = map_slab(FD).unwrap();
    retained.retain();
    let data = bpftime_get_array_map_raw_data(FD).cast::<[u64; 2]>();
    assert_eq!(put(FD, &0, &123u64, ANY, true), 0);
    bpftime_close(FD);
    create(FD, a);
    // The retained map owns both entries until release, even after fd reuse.
    assert!(data.is_aligned() && segment::bounds(data as u64, size_of::<[u64; 2]>() as u64));
    let entries = data.as_mut().unwrap();
    assert_eq!(entries[0], 123);
    entries[0] = 456;
    assert_eq!(read::<u64>(lookup(FD, &0, true)), 0);
    release_map(retained);
}}

fixture! { in_shm, lru_writers_bypass_the_global_lock, || unsafe {
    create(FD, attr(LRU_HASH, 4, 8, 16));
    with_map_lock(FD, 15, |lock| {
        let _guard = lock.acquire().unwrap();
        let skips = bpftime_shm_lock_trylock_skips();
        parallel(2, |key| assert_eq!(put(FD, &key, &42u64, ANY, false), 0));
        assert_eq!(bpftime_shm_lock_trylock_skips(), skips);
        assert_eq!(put(FD, &9, &42u64, ANY, true), 0);
    }).unwrap();
}}

fixture! { in_shm, duplicate_queue_recovers_after_owner_death, || unsafe {
    create(6, attr(QUEUE, 0, 8, 64));
    assert_eq!(maps_dup(6, 7), 7);
    let lock = |fd| with_map_lock(fd, 0, core::ptr::from_ref);
    assert!(lock(6).is_some() && lock(6) == lock(7));
    let push = |fd, mut v: u64| bpftime_map_apply(fd, 5, null(), out(&mut v), EXIST, true);
    let pop = |fd, v: &mut u64| bpftime_map_apply(fd, 7, null(), out(v), 0, true);
    parallel(4, |id| {
        let fd = 6 + (id & 1) as i32;
        for i in 0..2000 {
            retry_busy(|| push(fd, u64::from(id) * 10000 + i));
            retry_busy(|| pop(13 - fd, &mut 0));
        }
    });
    let last = mmap(null_mut(), 8, 3, 0x21, -1, 0).cast::<u64>();
    assert_ne!(last as isize, -1);
    let mut v = 0;
    for round in 1..=200 {
        *last = 0;
        let pid = child(|| for i in (round << 32)..=u64::MAX {
            last.write_volatile(i);
            push(6, i);
            pop(6, &mut v);
        });
        thread::sleep(Duration::from_micros(200 + round % 20 * 100));
        assert_eq!(kill(pid, 9), 0);
        wait(pid, 9);
        if pop(7, &mut v) == 0 { assert_eq!(v, last.read_volatile()) }
        assert_ne!(pop(6, &mut v), 0);
    }
    assert_eq!(munmap(last.cast(), 8), 0);
    assert_eq!((push(6, 42), pop(7, &mut v), v), (0, 0, 42));
}}

#[test]
fn handler_bounds() {
    let vars = [
        ("BPFTIME_MAX_FD_COUNT", "128"),
        ("BPFTIME_ASYNC_EXEC", "*:1"),
    ];
    in_segment(&vars, || unsafe {
        let h = segment::mapped().unwrap();
        let ring = bpftime_async_ring();
        assert!(!ring.is_null());
        // A peer changing header metadata cannot redirect this session's views.
        h.count.store(0, Relaxed);
        h.ring.store(0, Relaxed);
        assert_eq!(bpftime_async_ring(), ring);
        assert_eq!(bpftime_capacity(), 128);
        let probe = |fd| probe_event(fd, 0, c"test".as_ptr(), 0, 8, 0);
        assert_eq!(probe(0), 0);
        for fd in [128, 129] {
            assert_eq!(probe(fd), -ENOSPC as i32);
            assert!(bpftime_handler(fd, 0).is_null());
        }
        assert!(bpftime_handler(-1, 0).is_null() && !bpftime_handler(0, 4).is_null());
        let a = attr(ARRAY, 4, 4, 1);
        let alloc = |fd, name: &CStr| bpftime_maps_create(fd, name.as_ptr(), a);
        for fd in (3..128).rev() {
            assert_eq!(alloc(-1, c"bounds"), fd);
        }
        let full = [-1, 128].map(|fd| alloc(fd, c"overflow"));
        assert_eq!(full, [-ENOSPC as i32; 2]);
    });
}

unsafe fn external_ops(ops: MapOps) {
    unsafe { (*bpftime_config()).allow_non_buildin_map_types = true };
    assert_eq!(unsafe { register_map_ops(2000, ops) }, 0);
}

fixture! { in_shm, reserved_slot_reclaimed_after_disposal, || unsafe {
    use crate::shm::handler_manager as hm;
    use core::sync::atomic::AtomicI32;
    static REUSE: AtomicI32 = AtomicI32::new(0);
    unsafe extern "C" fn free(fd: i32) {
        // Try to claim the fd during disposal.
        REUSE.store(unsafe { bpftime_maps_create(fd, c"early".as_ptr(), attr(ARRAY, 4, 4, 1)) }, Relaxed);
    }
    external_ops(MapOps { free: Some(free), ..Default::default() });
    bpftime_fd_hooks(Some(core::convert::identity), None, None);
    for reset in [true, false] {
        create(3, attr(2000, 4, 8, 1));
        if reset {
            // Leave a complete payload at RESERVED, as if the publisher died.
            let slots = segment::table();
            assert!(hm::claim_live(slots, 3) && hm::installed(slots, 3));
            assert!(bpftime_handler(3, 0).is_null());
            assert_eq!(bpftime_reserve_fd(), 4);
            bpftime_epoch(true);
        } else {
            bpftime_close(3);
        }
        assert_eq!((REUSE.swap(0, Relaxed), bpftime_reserve_fd()), (-EEXIST as i32, 3));
    }
}}

#[test]
fn concurrent_segment_allocations_reclaim_full_capacity() {
    in_segment(&[("BPFTIME_ASYNC_EXEC", "")], || {
        // Probe the first available payload after any async ring reserved at startup.
        let (base, len) = segment::state_mapping().unwrap();
        let first = segment::allocate(8, 8).unwrap();
        let start = first.addr() - base.addr();
        let capacity = len - start;
        let large = (capacity / 8).min(2 << 20) & !7;
        segment::deallocate(first);
        let check_capacity = || segment::deallocate(segment::allocate(capacity, 8).unwrap());
        check_capacity();

        let base_addr = base.addr();
        for round in 0..32 {
            let spans = Mutex::new([(0, 0); 4]);
            parallel(4, |i| {
                let bytes = if round % 2 == 0 || i % 2 == 0 {
                    large
                } else {
                    64
                };
                let deadline = Instant::now() + Duration::from_secs(2);
                let p = loop {
                    if let Some(p) = segment::allocate(bytes, 8) {
                        break p;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "could not allocate {bytes} bytes"
                    );
                    thread::yield_now();
                };
                spans.lock().unwrap()[i as usize] = (p.addr() - base_addr, bytes);
            });

            // Keep all four spans live until the workers join. A contended free
            // can silently skip a span, so release them serially.
            let mut spans = spans.into_inner().unwrap();
            spans.sort_unstable();
            let mut end = start;
            for (off, bytes) in spans {
                assert!(off >= end, "overlapping allocations");
                let p = span::<u8>(base, len, off, bytes).unwrap();
                end = off + bytes;
                let payload = unsafe { core::slice::from_raw_parts_mut(p, bytes) };
                assert!(payload.iter().all(|&b| b == 0));
                payload.fill(0xa5); // Make the next allocation prove it clears reused bytes.
                segment::deallocate(p);
            }
        }
        check_capacity();
    });
}

fixture! { in_shm, reject_unversioned_map_layouts, || unsafe {
    // A full-sized segment with the old fixed marker passes the geometry checks.
    segment::mapped().unwrap().magic.store(0x42504654494d4506, Release);
    for mode in [1, 3] {
        bpftime_initialize_global_shm(mode);
        assert!(!bpftime_global_shm_is_initialized());
    }
}}

fixture! { in_shm, abandoned_reservations_and_external_callbacks, || unsafe {
    unsafe extern "C" fn abandon(_: i32, _: Name, _: MapAttr) -> i32 { unsafe { _exit(0) } }
    unsafe extern "C" fn get(_: i32, k: *const u8, _: bool) -> *mut u8 {
        static VALUES: [AtomicU64; 100] = [const { AtomicU64::new(0) }; 100];
        VALUES[(unsafe { k.cast::<u32>().read_unaligned() }) as usize].as_ptr().cast()
    }
    unsafe extern "C" fn set(fd: i32, k: *const u8, v: *const u8, _: u64, sys: bool) -> i64 {
        let entry = unsafe { AtomicU64::from_ptr(get(fd, k, sys).cast()) };
        entry.store(unsafe { v.cast::<u64>().read_unaligned() }, Relaxed);
        0
    }
    let high = bpftime_reserve_fd();
    assert!(high > 5);
    let (array, external) = (attr(ARRAY, 4, 4, 1), attr(2000, 4, 8, 100));
    create(5, array);
    for fd in [3, high] {
        run_child(0, || {
            external_ops(MapOps { alloc: Some(abandon), ..Default::default() });
            bpftime_maps_create(fd, c"abandoned".as_ptr(), external);
            _exit(1);
        });
        let collision = || {
            assert!(bpftime_handler(fd, 0).is_null());
            assert_eq!(bpftime_maps_create(fd, c"taken".as_ptr(), array), -EEXIST as i32);
        };
        collision();
        assert_eq!((maps_dup(5, fd), bpftime_map_refs(5)), (-EEXIST as i32, 1));
        bpftime_close(fd);
        collision();
    }
    assert_eq!(bpftime_reserve_fd(), high - 1);
    bpftime_fd_hooks(Some(core::convert::identity), Some(drop), None);
    assert_eq!(bpftime_reserve_fd(), 4);
    bpftime_fd_hooks(None, None, None);
    create(4, array);
    bpftime_epoch(true);
    assert_eq!(bpftime_reserve_fd(), high);
    for fd in [3, 4, high] { create(fd, array) }
    external_ops(MapOps { lookup: Some(get), update: Some(set), ..Default::default() });
    // Opting into external maps must not claim a built-in device type.
    let device = attr(1513, 4, 8, 1);
    assert_eq!(bpftime_maps_create(FD, c"device".as_ptr(), device), -EOPNOTSUPP as i32);
    create(FD, external);
    for k in 0..100u32 { assert_eq!(put(FD, &k, &!u64::from(k), ANY, false), 0) }
    for k in 0..100u32 { assert_eq!(read::<u64>(lookup(FD, &k, false)), !u64::from(k)) }
    bpftime_close(FD);
}}

fixture! { in_shm, handler_inputs_and_spill_reuse, || unsafe {
    let name = |n| std::ffi::CString::new(vec![b'k'; n]).unwrap();
    let (limit, long) = (name(2048), name(1456));
    assert_eq!(bpftime_maps_create(10, name(72).as_ptr(), attr(ARRAY, 4, 4, 1)), -ENAMETOOLONG);
    let word = ptr(&0u64);
    let end = (usize::MAX - 7) as *const u8;
    for (p, n) in [(null(), 1), (word, 0), (word, usize::MAX), (end, 1)] {
        let rc = preserves_errno(|| bpftime_progs_create(10, p, n, c"invalid".as_ptr(), 0));
        assert_eq!(rc, -EINVAL as i32);
    }
    let probe = |s: &CStr, off| bpftime_uprobe_create(11, process::id() as i32, s.as_ptr(), off, false, 0);
    assert_eq!(preserves_errno(|| probe(c"libc.so.6", u64::MAX)), -EINVAL as i32);
    assert_eq!(probe(&limit, 0), -ENAMETOOLONG);
    assert!((10..=11).all(|fd| bpftime_handler(fd, 0).is_null()));
    assert!(bpftime_aot(10, word, 8).is_null());
    assert_eq!(bpftime_progs_create(10, word, 1, c"prog".as_ptr(), 0), 10);
    for byte in [1u8, 2] {
        assert_eq!(read::<u8>(bpftime_aot(10, &byte, 1)), byte);
        assert_eq!(read::<u8>(bpftime_aot(10, null(), 0)), byte);
    }
    let kprobe = |s: &CStr| probe_event(12, 0, s.as_ptr(), 0, 8, 0);
    assert_eq!(kprobe(&limit), -ENAMETOOLONG);
    for _ in 0..2 {
        assert_eq!(kprobe(&long), 12);
        assert!(bpftime_handler(12, 4).as_ref().is_some_and(|h| h.spill >= 0));
        assert_eq!(CStr::from_ptr(bpftime_handler_name(12)), long.as_c_str());
        bpftime_close(12);
    }
}}

fixture! { in_shm, perf_link_ignores_lddw_payload, || unsafe {
    for fd in [3, 4] { create(fd, attr(ARRAY, 4, 4, 1)) }
    // The LDDW payload looks like another map reference.
    let code = [(3u64 << 32) | 0x2018, (4u64 << 32) | 0x1018];
    assert_eq!(bpftime_progs_create(5, ptr(&code), 2, c"read".as_ptr(), 2), 5);
    assert_eq!([3, 4].map(|fd| bpftime_is_map_referenced_by_prog(fd)), [1, 0]);
    let link = |target| bpftime_link_create(6, out(&mut [5u32, target, 41, 0, 0, 0]).cast());
    assert_eq!(preserves_errno(|| link(4)), -EBADF);
    assert_eq!(probe_event(7, 0, null(), 1, 2, 0), 7);
    assert_eq!(link(7), 6);
    bpftime_close(5);
    assert_eq!(bpftime_is_map_referenced_by_prog(3), 0);
    assert!(bpftime_handler(6, 0).is_null());
}}

#[test]
fn exhaustion_preserves_attached_maps() {
    in_segment(SMALL, || unsafe {
        create(5, attr(ARRAY, 4, 4, 10));
        assert_eq!(put(5, &0, &42, 0, true), 0);
        let big = attr(ARRAY, 4, 4096, 4096);
        assert_eq!(bpftime_maps_create(6, c"big".as_ptr(), big), -ENOMEM as i32);
        assert!(bpftime_handler(6, 0).is_null());
        let code = vec![0u64; 600000];
        let rc = bpftime_progs_create(5, code.as_ptr().cast(), code.len(), c"big".as_ptr(), 0);
        assert_eq!(rc, -ENOMEM as i32);
        let check = || assert_eq!(read::<u32>(lookup(5, &0, true)), 42);
        check();
        run_child(0, || {
            bpftime_initialize_global_shm(1);
            check();
        });
    });
}

fn pin(cpu: i32) {
    assert_eq!(set_affinity(cpu), 0);
}

fn set_affinity(cpu: i32) -> i32 {
    let mut set = [0u64; 16];
    set[cpu as usize / 64] = 1 << (cpu % 64);
    unsafe { sched_setaffinity(0, 128, set.as_ptr()) }
}

fixture! { in_shm, map_free_local_program_runs_without_shared_memory, || unsafe {
    let vm_name = (*bpftime_config()).vm_name;
    bpftime_remove_global_shm();
    bpftime_initialize_global_shm(2); // SHM_NO_CREATE
    assert!(bpftime_global_shm_is_initialized());
    assert_eq!(bpftime_capacity(), 0);
    assert_eq!((*bpftime_config()).vm_name, vm_name);
    program(c"map_free_local", &mut [0xb7 | (42 << 32), 0x95], |p| {
        let vm = bpftime_init_standalone(p);
        assert!(!p.vm.is_null());
        assert_eq!(bpftime_rs_load(p, false, vm), 0);
        let mut result = 0;
        assert_eq!(bpftime_rs_exec(p, null_mut(), 0, &mut result, false, null()), 0);
        assert_eq!(result, 42);
    });
}}

fixture!(in_shm, no_vcpu_slots_fall_back_to_host_cpu, || {
    assert!(vcpu_slot_count() > 0);
    unsafe { bpftime_destroy_global_shm() };
    assert_eq!((bpftime_capacity(), vcpu_slot_count()), (0, 0));
    let exec = execution_tls().unwrap();
    assert!(exec.enter(false));
    let cpu = my_sched_getcpu();
    let host = platform::current_cpu(exec);
    assert!(host >= 0);
    assert_eq!((cpu, bpftime_get_perf_output_cpu()), (host, host));
    exec.leave();
});

type CpuProbe = extern "C" fn(u64, u64, u64, u64, u64) -> u64;
fn with_cpu_probe(helper: CpuProbe, test: impl FnOnce(&(dyn Fn(i32) -> u64 + Sync))) {
    let mut code = [0x1161, 500 << 32 | 0x85, 0x95];
    program(c"cpu_probe", &mut code, |p| unsafe {
        let vm = (*bpftime_config()).vm_name.as_ptr();
        bpftime_rs_prog_init(p, vm);
        assert_eq!(register_helper(p, 500, p.name, helper as Ptr), 0);
        assert_eq!(bpftime_rs_load(p, false, vm), 0);
        let prog = ptr(p) as usize;
        test(&|mut arg| {
            let mut result = 0;
            let ctx = out(&mut arg).cast();
            let rc = bpftime_rs_exec(prog as _, ctx, 4, &mut result, false, null());
            assert_eq!(rc, 0);
            result
        });
    });
}

fixture! { in_shm, concurrent_executions_on_one_cpu, || {
    extern "C" fn overlap(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
        static ENTERED: AtomicU32 = AtomicU32::new(0);
        ENTERED.fetch_add(1, Relaxed);
        let start = Instant::now();
        while ENTERED.load(Relaxed) < 2 {
            if start.elapsed() >= Duration::from_secs(2) { return 0 }
            thread::yield_now();
        }
        1
    }
    let cpu = platform::current_cpu(execution_tls().unwrap());
    with_cpu_probe(overlap, |run| parallel(2, |_| {
        pin(cpu);
        assert_eq!(run(0), 1, "BPF executions did not overlap");
    }));
}}

fixture! { in_shm, cpu_identity_across_migration, || unsafe {
    extern "C" fn migrate(target: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
        let cpu = my_sched_getcpu();
        if set_affinity(target as i32) != 0 || bpftime_get_perf_output_cpu() != cpu {
            return u64::MAX;
        }
        (cpu as u64) << 32 | my_sched_getcpu() as u64
    }
    bpftime_initialize_global_shm(2);
    let mut allowed = [0u64; 16];
    assert_eq!(sched_getaffinity(0, 128, allowed.as_mut_ptr()), 0);
    let first = platform::current_cpu(execution_tls().unwrap());
    let available = |&i: &i32| i != first && allowed[i as usize / 64] & (1 << (i % 64)) != 0;
    let Some(next) = (0..1024).find(available) else {
        return std::eprintln!("SKIP: Migration requires two CPUs");
    };
    pin(first);
    with_cpu_probe(migrate, |run| for (from, to) in [(first, next), (next, first)] {
        assert_eq!(run(to), (from as u64) << 32 | from as u64);
    });
}}

fixture! { in_shm, dead_vcpu_owner_and_borrowed_slot, || unsafe {
    run_child(9, || {
        assert_eq!(try_lease_vcpu(0), 0);
        raise(9);
    });
    assert_eq!(try_lease_vcpu(0), 0);
    release_vcpu(0);
    let exec = execution_tls().unwrap();
    let (cpu, slots) = (platform::current_cpu(exec), bpftime_possible_cpus());
    pin(cpu);
    let check = |expected| {
        assert!(exec.enter(false));
        assert_eq!(my_sched_getcpu(), expected);
        assert_eq!(bpftime_get_perf_output_cpu(), if expected < 0 { cpu } else { expected });
        assert_eq!(platform::current_cpu(exec), cpu);
        exec.leave();
    };
    check(cpu);
    assert_eq!(try_lease_vcpu(cpu), cpu);
    check(if slots > 1 { (cpu + 1) % slots } else { -1 });
    release_vcpu(cpu);
}}

#[cfg(map_fixtures)]
#[path = "maps/preload.rs"]
mod preload;
