// SPDX-License-Identifier: MIT
//! Map contracts through the runtime ABI. Each test owns its descriptor table.
extern crate std;
use super::dispatch::*;
use crate::{ffi::*, sys::*};
use core::{
    ffi::{c_void, CStr},
    ptr::{null, null_mut},
    sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed},
};
use std::{
    env, format,
    process::{self, Command},
    sync::{Barrier, Mutex},
    thread,
    time::{Duration, Instant},
    vec,
    vec::Vec,
};

const LRU_HASH: i32 = 9;
const LRU_PERCPU_HASH: i32 = 10;
const PERCPU_ARRAY: i32 = 6;
const ARRAY_OF_MAPS: i32 = 12;
const ANY: u64 = 0;
const NOEXIST: u64 = 1;
const EXIST: u64 = 2;
const FD: i32 = 7;
const SMALL: &[(&str, &str)] = &[
    ("BPFTIME_SHM_MEMORY_MB", "4"),
    ("BPFTIME_MAX_FD_COUNT", "128"),
];

extern "C" {
    fn __errno_location() -> *const i32;
    fn getpagesize() -> i32;
}

// The descriptor table, configuration and skip counters are process-global.
// Re-exec just this case without mutating a threaded parent's environment.
fn in_shm(run: impl FnOnce()) {
    in_segment(&[], run);
}
fn in_segment(vars: &[(&str, &str)], run: impl FnOnce()) {
    let current = thread::current();
    let case = current.name().unwrap_or_else(|| panic!("unnamed test"));
    if env::var("BPFTIME_MAP_TEST_CHILD").as_deref() == Ok(case) {
        unsafe { bpftime_initialize_global_shm(0) };
        assert!(bpftime_global_shm_is_initialized());
        run();
        unsafe { bpftime_destroy_global_shm() };
        return;
    }
    // Avoid exhausting /dev/shm with parallel 16 MiB segments.
    static SEGMENT: Mutex<()> = Mutex::new(());
    let _guard = SEGMENT.lock().unwrap_or_else(|e| e.into_inner());
    let name = format!("bpftime-maps-{}", process::id());
    let result = Command::new(env::current_exe().unwrap_or_else(|e| panic!("{e}")))
        .args(["--exact", case, "--nocapture"])
        .env("BPFTIME_MAP_TEST_CHILD", case)
        .env("BPFTIME_GLOBAL_SHM_NAME", &name)
        .env("BPFTIME_SHM_MEMORY_MB", "16")
        .envs(vars.iter().copied())
        .output()
        .unwrap_or_else(|e| panic!("{e}"));
    let _ = std::fs::remove_file(format!("/dev/shm/{name}"));
    assert!(result.status.success(), "{result:?}");
    if !result.stderr.is_empty() {
        std::eprint!("{}", std::string::String::from_utf8_lossy(&result.stderr));
    }
}
fn attr(ty: i32, key_size: u32, value_size: u32, max_ents: u32) -> MapAttr {
    MapAttr {
        ty,
        key_size,
        value_size,
        max_ents,
        flags: (ty == LPM_TRIE) as u64,
        ..unsafe { core::mem::zeroed() }
    }
}
fn create(fd: i32, a: MapAttr) {
    assert_eq!(unsafe { bpftime_maps_create(fd, c"map".as_ptr(), a) }, fd);
}
fn ptr<T>(x: &T) -> *const u8 {
    core::ptr::from_ref(x).cast()
}
fn out<T>(x: &mut T) -> *mut u8 {
    core::ptr::from_mut(x).cast()
}
unsafe fn put<K, V>(fd: i32, k: &K, v: &V, f: u64, sys: bool) -> i64 {
    bpftime_map_update_elem_with_origin(fd, ptr(k), ptr(v), f, sys)
}
unsafe fn lookup<K>(fd: i32, k: &K, sys: bool) -> *const u8 {
    bpftime_map_lookup_elem_with_origin(fd, ptr(k), sys)
}
unsafe fn delete<K>(fd: i32, k: &K, sys: bool) -> i64 {
    bpftime_map_delete_elem_with_origin(fd, ptr(k), sys)
}
unsafe fn read<T: Copy + Default>(p: *const u8) -> T {
    assert!(!p.is_null());
    let mut value = T::default();
    atomic_load_bytes(p, out(&mut value), size_of::<T>());
    value
}
fn preserves_errno<T>(f: impl FnOnce() -> T) -> T {
    unsafe { *__errno_location().cast_mut() = 33 }; // EDOM
    let result = f();
    assert_eq!(unsafe { *__errno_location() }, 33);
    result
}

#[test]
fn helper_errors_and_fd_truncation() {
    in_shm(|| unsafe {
        create(1401, attr(LRU_HASH, 4, 8, 2));
        create(1404, attr(ARRAY, 4, 8, 1));
        let (key, absent, zero, value) = (7u32, 8u32, 0u32, 0x1122334455667788u64);
        let update =
            |m, k, f| bpftime_map_update_elem_helper(m, k, ptr(&value) as u64, f, 0) as i64;
        let remove = |m, k| bpftime_map_delete_elem_helper(m, k, 0, 0, 0) as i64;
        let (k, a, z) = (ptr(&key) as u64, ptr(&absent) as u64, ptr(&zero) as u64);
        assert_eq!(update(1401, k, ANY), 0);
        assert_eq!(update(1401, k, NOEXIST), -EEXIST);
        assert_eq!(update(1401, a, EXIST), -ENOENT);
        assert_eq!(remove(1401, a), -ENOENT);
        assert_eq!(remove(1401, k), 0);
        let get = |m| bpftime_map_lookup_elem_helper(m, z, 0, 0, 0);
        assert_eq!(update(1404, z, ANY), 0);
        assert_ne!(get(1404), 0);
        for hi in [1, u32::MAX as u64] {
            let bogus = hi << 32 | 1404;
            assert_eq!(get(bogus), 0);
            assert!(update(bogus, z, ANY) < 0);
            assert!(remove(bogus, z) < 0);
        }
        assert_eq!(read::<u64>(get(1404) as _), value);
    });
}

#[test]
fn per_cpu_helper_and_delete_bounds() {
    in_shm(|| unsafe {
        assert_eq!(helper_entries(2).iter().filter(|e| e.id == 195).count(), 1);
        let n = bpftime_possible_cpus() as usize;
        let values: Vec<_> = (0..n as u64).map(|i| 0x1000 + i).collect();
        let key = 0u32;
        for ty in [PERCPU_ARRAY, PERCPU_HASH, LRU_PERCPU_HASH, ARRAY] {
            create(FD, attr(ty, 4, 8, 2));
            assert_eq!(
                bpftime_map_update_elem(FD, ptr(&key), values.as_ptr().cast(), ANY),
                0
            );
            let get = |k: &u32, i| {
                bpftime_map_lookup_percpu_elem_helper(FD as u64, ptr(k) as u64, i, 0, 0)
            };
            for (i, &v) in values.iter().enumerate() {
                let p = get(&key, i as u64);
                assert_eq!(p != 0, ty != ARRAY);
                if p != 0 {
                    assert_eq!(read::<u64>(p as _), v)
                }
            }
            assert_eq!(get(&key, n as u64), 0);
            assert_eq!(get(&3, 0), 0);
            bpftime_close(FD);
        }
        create(FD, attr(PERCPU_HASH, 4, 8, 16));
        let mut buf = vec![0xdeadbeefcafeu64; n + 1];
        assert_eq!(
            bpftime_map_update_elem(FD, ptr(&key), values.as_ptr().cast(), ANY),
            0
        );
        assert_eq!(
            bpftime_map_apply(FD, 3, ptr(&key), buf.as_mut_ptr().cast(), 0, true),
            0
        );
        assert_eq!(&buf[..n], values);
        assert_eq!(buf[n], 0xdeadbeefcafe);
        assert!(
            bpftime_rs_hash_lookup_ptr(bpftime_map_storage(FD), ptr(&key), null_mut(), 0).is_null()
        );
    });
}

#[test]
fn access_flags_depend_on_origin() {
    in_shm(|| unsafe {
        let (k, v) = (1u32, 0x1234u64);
        for ty in [HASH, LRU_HASH, QUEUE] {
            let a = attr(ty, if ty == QUEUE { 0 } else { 4 }, 8, 8);
            create(1, MapAttr { flags: 8, ..a }); // RDONLY
            create(2, MapAttr { flags: 16, ..a }); // WRONLY
            if ty == QUEUE {
                let mut value = v;
                let mut q =
                    |fd, op, sys| bpftime_map_apply(fd, op, null(), out(&mut value), ANY, sys);
                assert_eq!(q(1, 5, false), 0);
                assert_eq!(preserves_errno(|| q(1, 5, true)), -EPERM);
                assert_eq!(q(1, 6, true), 0);
                assert_eq!(q(1, 7, false), 0);
                assert_eq!(q(2, 5, true), 0);
                assert_eq!(preserves_errno(|| q(2, 6, true)), -EPERM);
                assert_eq!(q(2, 7, false), 0);
            } else {
                assert_eq!(put(1, &k, &v, ANY, false), 0);
                assert!(!bpftime_map_lookup_elem(1, ptr(&k)).is_null());
                preserves_errno(|| {
                    assert_eq!(bpftime_map_update_elem(1, ptr(&k), ptr(&v), ANY), -EPERM);
                    assert_eq!(delete(1, &k, true), -EPERM);
                });
                assert_eq!(delete(1, &k, false), 0);
                assert_eq!(bpftime_map_update_elem(2, ptr(&k), ptr(&v), ANY), 0);
                assert!(!lookup(2, &k, false).is_null());
                preserves_errno(|| {
                    let mut err = 0;
                    assert!(bpftime_map_lookup_elem(2, ptr(&k)).is_null());
                    assert!(bpftime_map_lookup(2, ptr(&k), &mut err).is_null());
                    assert_eq!(err, -EPERM as i32);
                    assert_eq!(
                        bpftime_map_get_next_key(2, null(), out(&mut 0u32)),
                        -EPERM as i32
                    );
                });
                assert_eq!(delete(2, &k, false), 0);
            }
            bpftime_close(1);
            bpftime_close(2);
        }
    });
}

// Stop background readers even when the foreground assertion fails.
fn race(n: usize, work: impl Fn(usize) + Sync, foreground: impl FnOnce()) {
    let ready = Barrier::new(n + 1);
    let stop = AtomicBool::new(false);
    struct Finish<'a>(&'a AtomicBool);
    impl Drop for Finish<'_> {
        fn drop(&mut self) {
            self.0.store(true, Relaxed)
        }
    }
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
        let _finish = Finish(&stop);
        ready.wait();
        foreground();
    });
}
fn parallel(n: u32, work: impl Fn(u32) + Sync) {
    let start = Barrier::new(n as usize);
    thread::scope(|s| {
        for i in 0..n {
            let (work, start) = (&work, &start);
            s.spawn(move || {
                start.wait();
                work(i);
            });
        }
    });
}

#[test]
fn nested_maps_reject_empty_ids_and_never_alias_recycled_slots() {
    in_shm(|| unsafe {
        create(1, attr(ARRAY_OF_MAPS, 4, 4, 2));
        for k in [0, 2] {
            assert!(lookup(1, &k, true).is_null())
        }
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
        race(
            1,
            |_| assert!(ids.contains(&(lookup(FD, &1, false) as i32))),
            || {
                for i in 0..200_000 {
                    set(1, ids[i & 1])
                }
            },
        );
        for sys in [false, true] {
            let a = 0x0a0a0a0a;
            set(1, a);
            let hit = AtomicBool::new(false);
            race(
                1,
                |_| {
                    let p = lookup(FD, &1, sys);
                    if !p.is_null() {
                        assert_eq!(if sys { read::<i32>(p) } else { p as i32 }, a);
                        hit.store(true, Relaxed);
                    }
                },
                || {
                    for _ in 0..200_000 {
                        assert_eq!(delete(FD, &1, true), 0);
                        set(2, 0x0b0b0b0b);
                        assert_eq!(delete(FD, &2, true), 0);
                        set(1, a);
                    }
                },
            );
            assert!(hit.load(Relaxed));
        }
    });
}

#[test]
fn bloom_validation_flags_and_distribution() {
    in_shm(|| unsafe {
        for (size, n, extra, rc) in [
            (0, 10, 5, -22),
            (4, 0, 5, -22),
            (4, 10, 0, FD),
            (4, 10, 16, -22),
            (4, 10, 5, FD),
        ] {
            let a = MapAttr {
                map_extra: extra,
                ..attr(BLOOM_FILTER, 0, size, n)
            };
            assert_eq!(bpftime_maps_create(FD, c"filter".as_ptr(), a), rc);
            if rc == FD {
                bpftime_close(FD)
            }
        }
        let mut h = BloomFilter {
            value_size: 4,
            nr_hashes: 5,
            ..core::mem::zeroed()
        };
        let mut bits = vec![0; bpftime_rs_bloom_init(100, 5, &mut h.seed, &mut h.bit_mask)];
        h.bits = bits.as_mut_ptr();
        assert_eq!(bpftime_rs_bloom_peek(&mut h, ptr(&42)), -ENOENT);
        for x in [42, 123] {
            assert_eq!(bpftime_rs_bloom_push(&mut h, ptr(&x), ANY), 0)
        }
        for x in [42, 123] {
            assert_eq!(bpftime_rs_bloom_peek(&mut h, ptr(&x)), 0)
        }
        preserves_errno(|| {
            assert_eq!(bpftime_rs_bloom_push(&mut h, ptr(&42), EXIST), -EINVAL);
            assert_eq!(bpftime_rs_bloom_peek(&mut h, null()), -EINVAL);
            create(
                FD,
                MapAttr {
                    map_extra: 5,
                    ..attr(BLOOM_FILTER, 0, 4, 100)
                },
            );
            assert_eq!(
                bpftime_map_apply(FD, 7, null(), out(&mut 42), 0, false),
                -ENOTSUP
            );
            assert_eq!(
                bpftime_map_delete_elem_with_origin(FD, null(), false),
                -EOPNOTSUPP
            );
            bpftime_close(FD);
        });
        // An odd multiplier permutes the input space, so probes never overlap inserts.
        let sample = |i: u64| i.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(12345);
        for algo in [0, 1] {
            h.algo = algo;
            h.value_size = 8;
            let mut bits = vec![0; bpftime_rs_bloom_init(5000, 5, &mut h.seed, &mut h.bit_mask)];
            h.bits = bits.as_mut_ptr();
            for i in 0..4000 {
                assert_eq!(bpftime_rs_bloom_push(&mut h, ptr(&sample(i)), ANY), 0)
            }
            for i in 0..4000 {
                assert_eq!(bpftime_rs_bloom_peek(&mut h, ptr(&sample(i))), 0)
            }
            let mut hits = 0;
            for i in 4000..24000 {
                match bpftime_rs_bloom_peek(&mut h, ptr(&sample(i))) {
                    0 => hits += 1,
                    rc => assert_eq!(rc, -ENOENT),
                }
            }
            let expected = (1.0 - (-20000.0f64 / 65536.0).exp()).powi(5);
            assert!(
                hits as f64 / 20000.0 <= 5.0 * expected,
                "algo {algo}: {hits}"
            );
        }
    });
}

#[path = "maps/hash.rs"]
mod hash;
#[path = "maps/ring.rs"]
mod ring;
#[path = "maps/trie.rs"]
mod trie;

extern "C" {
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
    let pid = unsafe { fork() };
    assert!(pid >= 0);
    if pid == 0 {
        unsafe { alarm(90) };
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).is_ok();
        unsafe { _exit((!ok) as i32) }
    }
    pid
}
fn run_child(sig: i32, run: impl FnOnce()) {
    wait(child(run), sig);
}
fn wait(pid: i32, sig: i32) {
    let mut status = 0;
    loop {
        let rc = unsafe { waitpid(pid, &mut status, 0) };
        if rc == pid {
            break;
        }
        assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(4));
    }
    assert_eq!(status & !128, sig);
}

// A protected second page faults partway through the copy, with the write lock held.
unsafe fn kill_on_fault(run: impl FnOnce()) {
    let pid = child(|| {
        prctl(4, 0usize, 0usize, 0usize, 0usize); // PR_SET_DUMPABLE, this faulting child only
        extern "C" fn kill_writer(_: i32) {
            unsafe {
                raise(9);
            }
        }
        signal(11, kill_writer as *const () as usize);
        run();
    });
    wait(pid, 9);
}

unsafe fn fault(k: *const u8, erase: bool) {
    kill_on_fault(|| {
        let page = getpagesize() as usize;
        let buf = mmap(null_mut(), page * 2, 3, 0x22, -1, 0);
        assert_ne!(buf as isize, -1);
        assert_eq!(mprotect(buf.add(page), page, 0), 0);
        bpftime_map_apply(FD, if erase { 3 } else { 1 }, k, buf, ANY, true);
    });
}

unsafe fn keys(fd: i32, n: usize) -> Vec<u32> {
    let mut result = Vec::with_capacity(n);
    for i in 0..=n {
        let mut next = 0;
        let rc = bpftime_map_get_next_key(fd, result.last().map_or(null(), ptr), out(&mut next));
        if i == n {
            assert_eq!(rc, -ENOENT as i32)
        } else {
            assert_eq!(rc, 0);
            result.push(next)
        }
    }
    result
}

#[test]
fn array_iteration_and_shared_tables() {
    in_shm(|| unsafe {
        for fd in 1..=3 {
            create(fd, attr(if fd == 3 { ARRAY } else { HASH }, 4, 8, 1024));
        }
        let value = |k: u32| (k as u64) << 32 | 0xffffffff;
        let check = || {
            for fd in [1, 3] {
                for k in 0..100 {
                    assert_eq!(read::<u64>(lookup(fd, &k, false)), value(k))
                }
                let keys = keys(fd, if fd == 3 { 1024 } else { 100 });
                if fd == 3 {
                    assert!(keys.into_iter().eq(0..1024));
                }
            }
        };
        for fd in [1, 3] {
            for k in 0..100 {
                assert_eq!(put(fd, &k, &value(k), ANY, false), 0)
            }
        }
        check();
        let mut next = 9;
        assert_eq!(bpftime_map_get_next_key(3, ptr(&1024), out(&mut next)), 0);
        assert_eq!(next, 0);
        wait(
            child(|| {
                bpftime_destroy_global_shm();
                bpftime_initialize_global_shm(1);
                bpftime_close(2);
                check();
                for fd in [1, 3] {
                    for k in 0..100 {
                        bpftime_map_delete_elem_with_origin(fd, ptr(&k), false);
                    }
                    bpftime_close(fd);
                }
            }),
            0,
        );
        assert!(bpftime_next_live(0) < 0);
    });
}

#[test]
fn colliding_names_and_duplicate_lifetime() {
    in_shm(|| unsafe {
        let a = attr(HASH, 4, 8, 16);
        for (i, name) in [c"libc_malloc_cal", c"same", c""].into_iter().enumerate() {
            for fd in [1, 2].map(|n| n + 2 * i as i32) {
                assert_eq!(bpftime_maps_create(fd, name.as_ptr(), a), fd);
                assert_eq!(CStr::from_ptr(bpftime_handler_name(fd)), name);
                assert_eq!(put(fd, &1, &(99 + fd as u64), ANY, false), 0);
            }
        }
        let value = |fd| read::<u64>(lookup(fd, &1, false));
        for fd in 1..=6 {
            assert_eq!(value(fd), 99 + fd as u64)
        }
        assert_eq!(bpftime_maps_dup(1, 7), 7);
        let first = bpftime_map_storage(1);
        assert_eq!(first, bpftime_map_storage(7));
        bpftime_close(1);
        assert_eq!(value(7), 100);
        bpftime_close(7);
        assert_eq!(value(2), 101);
        for fd in 2..=6 {
            bpftime_close(fd)
        }
        create(1, a);
        assert_eq!(first, bpftime_map_storage(1));
    });
}

#[test]
fn stack_collisions_reuse_and_recycling() {
    in_shm(|| unsafe {
        let make = |n, depth: u32| {
            let mut h = bpftime_rs_trace_plan(4, depth * 8, n);
            h.slots = bpftime_map_storage(FD).cast();
            h
        };
        let bucket = |a: &[u64], n| (bpftime_rs_hash_stack_frames(a.as_ptr(), a.len()) % n) as u32;
        let fill = |h: *mut StackTraceMap, a: &[u64], reuse, fast| {
            bpftime_rs_stacktrace_fill(h, a.as_ptr(), a.len(), reuse, fast)
        };
        let check = |h: *mut StackTraceMap, id, a: &[u64]| {
            let p = bpftime_rs_stacktrace_lookup(h, id);
            assert!(!p.is_null());
            assert_eq!(core::slice::from_raw_parts(p, a.len()), a);
        };
        create(FD, attr(STACK_TRACE, 4, 255 * 8, 1000));
        let mut h = make(1000, 255);
        for a in [&[1, 2, 3, 4, 5][..], &[1, 2, 3]] {
            let id = bucket(a, 1000);
            assert_eq!(fill(&mut h, a, 0, 0), id as i64);
            check(&mut h, id, a);
            for len in [3, 5] {
                let mut b = vec![17; len];
                assert!((1..=20000).any(|v| {
                    b[0] = v;
                    bucket(&b, 1000) == id
                }));
                assert_eq!(fill(&mut h, &b, 0, 0), -EEXIST);
                check(&mut h, id, a);
                assert_eq!(fill(&mut h, &b, 0, 1), id as i64);
                check(&mut h, id, a);
                assert_eq!(fill(&mut h, &b, 1, 0), id as i64);
                check(&mut h, id, &b);
                assert_eq!(fill(&mut h, &b, 0, 0), id as i64);
                assert_eq!(fill(&mut h, a, 1, 0), id as i64);
            }
            assert_eq!(bpftime_rs_stacktrace_remove(&mut h, id, null_mut()), 0);
            assert!(bpftime_rs_stacktrace_lookup(&mut h, id).is_null());
            assert_eq!(
                bpftime_rs_stacktrace_remove(&mut h, id, null_mut()),
                -ENOENT
            );
        }
        bpftime_close(FD);
        create(FD, attr(STACK_TRACE, 4, 64, 128));
        let mut used = std::collections::BTreeSet::new();
        let stacks: Vec<_> = (0..8)
            .map(|i| {
                (1..)
                    .map(|n| [n, 0x1000 + i, 0x2000 + i])
                    .find(|a| used.insert(bucket(a, 128)))
                    .unwrap_or_else(|| panic!("no distinct bucket"))
            })
            .collect();
        parallel(8, |i| {
            let mut h = make(128, 8);
            let a = &stacks[i as usize];
            let id = bucket(a, 128);
            for _ in 0..64 {
                assert_eq!(fill(&mut h, a, 1, 0), id as i64);
                check(&mut h, id, a);
                let mut buf = [u64::MAX; 8];
                assert_eq!(
                    bpftime_rs_stacktrace_remove(&mut h, id, buf.as_mut_ptr()),
                    0
                );
                assert_eq!(&buf[..3], a);
                assert_eq!(buf[3], 0);
            }
        });
        let mut h = make(128, 8);
        for i in 0..=128 {
            assert!(bpftime_rs_stacktrace_lookup(&mut h, i).is_null())
        }
        assert_eq!(
            bpftime_rs_stacktrace_remove(&mut h, 128, null_mut()),
            -ENOENT
        );
    });
}

#[cfg(map_fixtures)]
#[path = "maps/native.rs"]
mod native;

#[test]
fn retained_array_survives_fd_reuse() {
    in_shm(|| unsafe {
        for size in [0, 1] {
            let a = attr(ARRAY, 4, size, 1 - size);
            let rc = bpftime_maps_create(FD, c"empty".as_ptr(), a);
            if rc < 0 {
                assert_eq!(rc, -EINVAL as i32);
            } else {
                assert!(bpftime_get_array_map_raw_data(FD).is_null());
                assert!(lookup(FD, &0, true).is_null());
                assert_eq!(put(FD, &0, &0u64, ANY, true), -EINVAL);
                bpftime_close(FD);
            }
        }
        let a = attr(ARRAY, 4, 8, 2);
        create(FD, a);
        let retained = bpftime_map_retain(FD);
        assert!(!retained.is_null());
        let data = bpftime_get_array_map_raw_data(FD).cast::<[u64; 2]>();
        assert_eq!(put(FD, &0, &123u64, ANY, true), 0);
        bpftime_close(FD);
        create(FD, a);
        // The retained map owns both entries until release, even after fd reuse.
        assert!(crate::shm::segment::bounds(
            data as u64,
            size_of::<[u64; 2]>() as u64
        ));
        assert!(data.is_aligned());
        let Some(entries) = data.as_mut() else {
            panic!("missing retained array")
        };
        assert_eq!(entries[0], 123);
        entries[0] = 456;
        assert_eq!(read::<u64>(lookup(FD, &0, true)), 0);
        bpftime_map_release(retained);
    });
}

#[test]
fn lru_writers_bypass_the_global_lock() {
    in_shm(|| unsafe {
        create(FD, attr(LRU_HASH, 4, 8, 16));
        let lock = bpftime_map_lock(FD, 15);
        assert!(!lock.is_null() && bpftime_shm_lock_acquire(lock, true) == 0);
        let skips = bpftime_shm_lock_trylock_skips();
        parallel(2, |key| assert_eq!(put(FD, &key, &42u64, ANY, false), 0));
        assert_eq!(bpftime_shm_lock_trylock_skips(), skips);
        assert_eq!(put(FD, &9, &42u64, ANY, true), 0);
        bpftime_shm_lock_release(lock);
    });
}

#[test]
fn duplicate_queue_recovers_after_owner_death() {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
        fn munmap(p: *mut u8, len: usize) -> i32;
    }
    in_shm(|| unsafe {
        create(6, attr(QUEUE, 0, 8, 64));
        assert_eq!(bpftime_maps_dup(6, 7), 7);
        assert_eq!(bpftime_map_lock(6, 0), bpftime_map_lock(7, 0));
        let push = |fd, mut v: u64| bpftime_map_apply(fd, 5, null(), out(&mut v), EXIST, true);
        let pop = |fd, v: &mut u64| bpftime_map_apply(fd, 7, null(), out(v), 0, true);
        parallel(4, |id| {
            let fd = 6 + (id & 1) as i32;
            for i in 0..2000 {
                assert_eq!(push(fd, u64::from(id) * 10000 + i), 0);
                assert_eq!(pop(13 - fd, &mut 0), 0);
            }
        });
        let last = mmap(null_mut(), 8, 3, 0x21, -1, 0).cast::<u64>();
        assert_ne!(last as isize, -1);
        let mut v = 0;
        for round in 1..=200 {
            *last = 0;
            let pid = child(|| {
                for i in (round << 32)..=u64::MAX {
                    last.write_volatile(i);
                    push(6, i);
                    pop(6, &mut v);
                }
            });
            thread::sleep(Duration::from_micros(200 + round % 20 * 100));
            assert_eq!(kill(pid, 9), 0);
            wait(pid, 9);
            if pop(7, &mut v) == 0 {
                assert_eq!(v, last.read_volatile());
            }
            assert_ne!(pop(6, &mut v), 0);
        }
        assert_eq!(munmap(last.cast(), 8), 0);
        assert_eq!(push(6, 42), 0);
        assert_eq!(pop(7, &mut v), 0);
        assert_eq!(v, 42);
    });
}

#[test]
fn handler_bounds() {
    in_segment(&[("BPFTIME_MAX_FD_COUNT", "128")], || unsafe {
        assert_eq!(bpftime_capacity(), 128);
        assert_eq!(bpftime_kprobe_create(0, c"test".as_ptr(), 0, false, 0), 0);
        for fd in [128, 129] {
            assert_eq!(
                bpftime_kprobe_create(fd, c"test".as_ptr(), 0, false, 0),
                -ENOSPC as i32
            );
            assert!(bpftime_handler(fd, 0).is_null());
        }
        assert!(bpftime_handler(-1, 0).is_null());
        assert!(!bpftime_handler(0, 4).is_null());
        let a = attr(ARRAY, 4, 4, 1);
        for fd in (3..128).rev() {
            assert_eq!(bpftime_maps_create(-1, c"bounds".as_ptr(), a), fd);
        }
        for fd in [-1, 128] {
            assert_eq!(
                bpftime_maps_create(fd, c"overflow".as_ptr(), a),
                -ENOSPC as i32
            );
        }
    });
}

#[test]
fn abandoned_reservations_and_external_callbacks() {
    extern "C" fn abandon(_: i32, _: *const core::ffi::c_char, _: MapAttr) -> i32 {
        unsafe { _exit(0) }
    }
    extern "C" fn floor(fd: i32) -> i32 {
        fd
    }
    extern "C" fn release(_: i32) {}
    static VALUES: [AtomicU64; 100] = [const { AtomicU64::new(0) }; 100];
    unsafe extern "C" fn get(_: i32, k: *const u8, _: bool) -> *mut u8 {
        VALUES[k.cast::<u32>().read_unaligned() as usize]
            .as_ptr()
            .cast()
    }
    unsafe extern "C" fn set(_: i32, k: *const u8, v: *const u8, _: u64, _: bool) -> i64 {
        VALUES[k.cast::<u32>().read_unaligned() as usize]
            .store(v.cast::<u64>().read_unaligned(), Relaxed);
        0
    }
    in_shm(|| unsafe {
        (*bpftime_config()).allow_non_buildin_map_types = true;
        let high = bpftime_reserve_fd();
        assert!(high > 5);
        let array = attr(ARRAY, 4, 4, 1);
        let external = attr(2000, 4, 8, 100);
        create(5, array);
        // Six function pointers in the public bpftime_map_ops order.
        let mut ops = [null::<()>(); 6];
        ops[0] = abandon as *const ();
        for fd in [3, high] {
            run_child(0, || {
                assert_eq!(bpftime_register_map_ops(2000, ptr(&ops)), 0);
                bpftime_maps_create(fd, c"abandoned".as_ptr(), external);
                _exit(1);
            });
            let collision = || bpftime_maps_create(fd, c"taken".as_ptr(), array);
            assert!(bpftime_handler(fd, 0).is_null());
            assert_eq!(collision(), -EEXIST as i32);
            assert_eq!(bpftime_maps_dup(5, fd), -EEXIST as i32);
            assert_eq!(bpftime_map_refs(5), 1);
            bpftime_close(fd);
            assert!(bpftime_handler(fd, 0).is_null());
            assert_eq!(collision(), -EEXIST as i32);
        }
        assert_eq!(bpftime_reserve_fd(), high - 1);
        bpftime_fd_hooks(Some(floor), Some(release), None);
        assert_eq!(bpftime_reserve_fd(), 4);
        bpftime_fd_hooks(None, None, None);
        create(4, array);
        bpftime_epoch(true);
        assert_eq!(bpftime_reserve_fd(), high);
        for fd in [3, 4, high] {
            create(fd, array);
        }
        ops[0] = null();
        ops[2] = get as *const ();
        ops[3] = set as *const ();
        assert_eq!(bpftime_register_map_ops(2000, ptr(&ops)), 0);
        create(FD, external);
        for k in 0..100u32 {
            assert_eq!(put(FD, &k, &!u64::from(k), 0, false), 0);
        }
        for k in 0..100u32 {
            assert_eq!(read::<u64>(lookup(FD, &k, false)), !u64::from(k));
        }
        bpftime_close(FD);
    });
}

#[test]
fn handler_inputs_and_spill_reuse() {
    in_shm(|| unsafe {
        let name = |n| std::ffi::CString::new(vec![b'k'; n]).unwrap_or_else(|e| panic!("{e}"));
        let limit = name(2048);
        let map = bpftime_maps_create(10, name(72).as_ptr(), attr(ARRAY, 4, 4, 1));
        assert_eq!(map, -ENAMETOOLONG);
        let word = ptr(&0u64);
        for (p, n) in [
            (null(), 1),
            (word, 0),
            (word, usize::MAX),
            ((usize::MAX - 7) as *const u8, 1),
        ] {
            let rc = preserves_errno(|| bpftime_progs_create(10, p, n, c"invalid".as_ptr(), 0));
            assert_eq!(rc, -EINVAL as i32);
        }
        let probe = |s: &CStr, off| {
            bpftime_uprobe_create(11, process::id() as i32, s.as_ptr(), off, false, 0)
        };
        assert_eq!(
            preserves_errno(|| probe(c"libc.so.6", u64::MAX)),
            -EINVAL as i32
        );
        assert_eq!(probe(&limit, 0), -ENAMETOOLONG);
        assert!((10..=11).all(|fd| bpftime_handler(fd, 0).is_null()));
        let kprobe = |s: &CStr| bpftime_kprobe_create(12, s.as_ptr(), 0, false, 0);
        assert_eq!(kprobe(&limit), -ENAMETOOLONG);
        let long = name(1456);
        for _ in 0..2 {
            assert_eq!(kprobe(&long), 12);
            let handler = bpftime_handler(12, 4);
            assert!(handler.as_ref().is_some_and(|h| h.spill >= 0));
            assert_eq!(CStr::from_ptr(bpftime_handler_name(12)), long.as_c_str());
            bpftime_close(12);
        }
    });
}

#[test]
fn perf_link_ignores_lddw_payload() {
    in_shm(|| unsafe {
        for fd in [3, 4] {
            create(fd, attr(ARRAY, 4, 4, 1));
        }
        // The LDDW payload looks like another map reference.
        let code = [(3u64 << 32) | 0x2018, (4u64 << 32) | 0x1018];
        assert_eq!(
            bpftime_progs_create(5, ptr(&code), 2, c"read".as_ptr(), 2),
            5
        );
        assert_eq!(bpftime_is_map_referenced_by_prog(3), 1);
        assert_eq!(bpftime_is_map_referenced_by_prog(4), 0);
        let link = |target| bpftime_link_create(6, out(&mut [5u32, target, 41, 0, 0, 0]).cast());
        assert_eq!(preserves_errno(|| link(4)), -EBADF);
        assert_eq!(bpftime_tracepoint_create(7, 0, 1), 7);
        assert_eq!(link(7), 6);
        bpftime_close(5);
        assert_eq!(bpftime_is_map_referenced_by_prog(3), 0);
        assert!(bpftime_handler(6, 0).is_null());
    });
}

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
    extern "C" {
        fn sched_setaffinity(pid: i32, n: usize, set: *const u64) -> i32;
    }
    let mut set = [0u64; 16];
    set[cpu as usize / 64] = 1 << (cpu % 64);
    assert_eq!(unsafe { sched_setaffinity(0, 128, set.as_ptr()) }, 0);
}

#[test]
fn cpu_identity_across_migration() {
    extern "C" {
        fn sched_getaffinity(pid: i32, n: usize, set: *mut u64) -> i32;
    }
    in_shm(|| unsafe {
        bpftime_initialize_global_shm(2);
        let mut allowed = [0u64; 16];
        assert_eq!(sched_getaffinity(0, 128, allowed.as_mut_ptr()), 0);
        let first = bpftime_get_current_cpu();
        let Some(next) =
            (0..1024).find(|&i| i != first && allowed[i as usize / 64] & (1 << (i % 64)) != 0)
        else {
            std::eprintln!("SKIP: Migration requires two CPUs");
            return;
        };
        pin(first);
        assert!(bpftime_enter_bpf_exec(false));
        assert_eq!(my_sched_getcpu(), first);
        pin(next);
        assert_eq!(my_sched_getcpu(), first);
        bpftime_leave_bpf_exec();
        assert!(bpftime_enter_bpf_exec(false));
        assert_eq!(my_sched_getcpu(), next);
        assert_eq!(bpftime_get_perf_output_cpu(), next);
        bpftime_leave_bpf_exec();
    });
}

#[test]
fn dead_vcpu_owner_and_borrowed_slot() {
    in_shm(|| unsafe {
        run_child(9, || {
            assert_eq!(bpftime_try_lease_vcpu(0), 0);
            raise(9);
        });
        assert_eq!(bpftime_try_lease_vcpu(0), 0);
        bpftime_release_vcpu(0);
        let cpu = bpftime_get_current_cpu();
        let slots = bpftime_possible_cpus();
        pin(cpu);
        assert!(bpftime_enter_bpf_exec(false));
        assert_eq!(my_sched_getcpu(), cpu);
        assert_eq!(bpftime_get_perf_output_cpu(), cpu);
        bpftime_leave_bpf_exec();
        assert_eq!(bpftime_try_lease_vcpu(cpu), cpu);
        assert!(bpftime_enter_bpf_exec(false));
        let borrowed = if slots > 1 { (cpu + 1) % slots } else { -1 };
        assert_eq!(my_sched_getcpu(), borrowed);
        assert_eq!(
            bpftime_get_perf_output_cpu(),
            if borrowed < 0 { cpu } else { borrowed }
        );
        assert_eq!(bpftime_get_current_cpu(), cpu);
        bpftime_leave_bpf_exec();
        bpftime_release_vcpu(cpu);
    });
}

#[cfg(map_fixtures)]
#[path = "maps/preload.rs"]
mod preload;
