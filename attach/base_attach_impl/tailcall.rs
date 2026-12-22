// SPDX-License-Identifier: MIT
include!("test/support.rs");
use std::sync::atomic::Ordering::*;

extern "C" {
    fn bpftime_shm_lock_try_acquire(lock: *const ShmLock) -> bool;
    fn bpftime_config() -> *mut RuntimeConfig;
    fn bpftime_rs_prog_unload(p: Ptr, destroy: bool) -> i32;
    fn bpftime_rs_load(p: Ptr, signal: bool, backend: Name) -> i32;
    fn bpftime_close(fd: i32);
    fn bpftime_map_lookup(fd: i32, key: &i32, err: &mut i32) -> Ptr;
    fn bpftime_is_prog_array(fd: i32) -> i32;
    fn bpftime_map_delete_elem(fd: i32, key: &i32) -> i64;
    fn bpftime_async_ring() -> *mut AsyncRing;
    fn bpftime_async_slot(i: i32) -> *mut AsyncSlot;
    fn bpftime_possible_cpus() -> i32;
    fn bpftime_vcpu_slot_count() -> i32;
    fn bpftime_rs_rules(text: Name, out: *mut AsyncRule, n: u32) -> u32;
    fn bpftime_audit_async_insns(code: *const u64, n: usize) -> u8;
    fn bpftime_callback_state() -> *mut CallbackPrefix;
    fn bpf_prog_load(
        kind: i32,
        name: Name,
        license: Name,
        code: *const u64,
        count: usize,
        opts: Ptr,
    ) -> i32;
    fn bpf_map_lookup_elem(fd: i32, key: &i32, value: &mut i32) -> i32;
}

#[repr(C)]
struct CallbackPrefix {
    set: Ptr,
    data: Ptr,
    ip: usize,
}

fn caller(mut prefix: Vec<u64>, map: u64, key: i32) -> i32 {
    prefix.extend([map, 0, mov(3, key), call(12), mov(0, 0xdead), EXIT]);
    prog(c"entry", 2, &prefix)
}

// User callers pass a raw handle. Async eligibility also needs a map relocation.
fn user_caller(prefix: Vec<u64>, pa: i32) -> i32 {
    caller(prefix, ins(0x18, 2, 0, 0, pa), 0)
}

fn async_caller(prefix: Vec<u64>, pa: i32, key: i32) -> i32 {
    caller(prefix, ins(0x18, 2, 1, 0, pa), key)
}

#[test]
fn user_tail_calls_and_thread_local_slots() {
    let _session = Session::new("");
    unsafe {
        (*bpftime_config()).jit_enabled = false;
        assert!(bpftime_async_ring().is_null());
        assert_eq!(bpftime_vcpu_slot_count(), bpftime_possible_cpus());
        let pa = map(3, 4);
        assert_ne!(bpftime_is_prog_array(pa), 0);
        let targets = [0, 1].map(|i| {
            let fd = prog(c"target", 1, &[mov(0, 0x1234), EXIT]);
            put(pa, i, fd);
            fd
        });
        let entry = user_caller(vec![], pa);
        let c = Collector::new();
        assert_eq!(c.run(entry, &mut 0u32), 0x1234);
        let start = std::sync::Barrier::new(2);
        thread::scope(|s| {
            for (i, fd) in targets.iter().enumerate() {
                let start = &start;
                s.spawn(move || {
                    let key = i as i32;
                    let slot = bpftime_map_lookup_elem(pa, &key);
                    start.wait();
                    for _ in 0..1000 {
                        assert_eq!(bpftime_map_lookup_elem(pa, &key), slot);
                        assert_eq!(slot.cast::<i32>().as_ref(), Some(fd));
                    }
                });
            }
        });
        let missing = |key, expected| {
            let mut err = 0;
            *__errno_location() = 33;
            assert!(bpftime_map_lookup(pa, &key, &mut err).is_null());
            assert_eq!((err, *__errno_location()), (expected, 33));
        };
        missing(4, -22);
        missing(2, -2);
        bpftime_close(targets[0]);
        assert!(bpftime_map_lookup_elem(pa, &0).is_null());
        missing(0, -2);
        assert_eq!(bpftime_map_delete_elem(pa, &1), 0);
        missing(1, -2);
    }
}

#[test]
fn bounded_entry_alias_and_replacement_contexts() {
    let _session = Session::new("");
    unsafe {
        (*bpftime_config()).jit_enabled = false;
    }
    let pa = map(3, 4);
    let entry = user_caller(vec![], pa);
    let alias = user_caller(vec![add(1, 4)], pa);
    let code = vec![
        mov(6, 0x41424344),
        ins(0x63, 10, 6, -64, 0),
        ins(0x63, 10, 6, -4, 0),
        copy(1, 10),
        add(1, -64),
    ];
    let replacement = user_caller(code, pa);
    let [word, padding, end, alias_padding] =
        [0, 8, 60, 4].map(|off| prog(c"read", 1, &[ins(0x61, 0, 1, off, 0), EXIT]));
    let c = Collector::new();
    put(pa, 0, word);
    assert_eq!(c.run(entry, &mut *Box::new(42u32)), 42);
    put(pa, 0, padding);
    assert_eq!(c.run(entry, &mut 42u32), 0);
    for target in [word, end] {
        put(pa, 0, target);
        assert_eq!(c.run(replacement, &mut 42u32), 0x41424344);
    }
    for (target, expected) in [(word, 0x22222222), (alias_padding, 0)] {
        put(pa, 0, target);
        let mut ctx = Box::new([0x11111111u32, 0x22222222]);
        assert_eq!(c.run(alias, &mut *ctx), expected);
    }
    let target = prog(
        c"large",
        7,
        &[ins(0x79, 0, 1, 248, 0), ins(0x62, 1, 0, 0, 0x1357), EXIT],
    );
    put(pa, 0, target);
    for jit in [false, true] {
        unsafe {
            (*bpftime_config()).jit_enabled = jit;
            let p = bpftime_program(c.ctx, entry);
            assert!(!p.is_null());
            assert_eq!(bpftime_rs_prog_unload(p, false), 0);
            let vm = if jit {
                (*bpftime_config()).vm_name.as_ptr()
            } else {
                null()
            };
            assert_eq!(bpftime_rs_load(p, false, vm), 0);
        }
        let mut large = [0u64; 32];
        large[31] = 0x12345678;
        assert_eq!(c.run(entry, &mut large), 0x12345678);
        assert_eq!(large[0], 0x1357);
    }
}

#[test]
fn foreground_and_collector_depth() {
    for jit in [false, true] {
        let _session = Session::new("");
        unsafe {
            (*bpftime_config()).jit_enabled = jit;
        }
        let pa = map(3, 4);
        let hop = [
            ins(0x79, 6, 1, 0, 0),
            ins(0x15, 6, 0, 10, 0),
            add(6, -1),
            ins(0x7b, 1, 6, 0, 0),
            ins(0x79, 7, 1, 8, 0),
            add(7, 1),
            ins(0x7b, 1, 7, 8, 0),
            mov(2, pa),
            mov(3, 0),
            call(12),
            mov(0, -1),
            EXIT,
            ins(0x79, 0, 1, 8, 0),
            EXIT,
        ];
        let chain = prog(c"chain", 7, &hop);
        let c = Collector::new();
        put(pa, 0, chain);
        let sample = PerfSample {
            pid: std::process::id() as i32,
            ..unsafe { zeroed() }
        };
        for (limit, ptr) in [(32, null()), (128, &sample as *const _)] {
            for (hops, expected) in [(limit, limit), (limit + 1, u64::MAX)] {
                let mut ctx = [0u64; 10];
                ctx[0] = hops;
                unsafe {
                    (*bpftime_tls_state()).sample = ptr;
                }
                assert_eq!((c.run(chain, &mut ctx), ctx[1]), (expected, hops));
            }
            unsafe {
                (*bpftime_tls_state()).sample = null();
            }
        }
    }
}

#[test]
fn kernel_target() {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    let required = env::var_os("BPFTIME_CI_REQUIRE_KERNEL_TAILCALL").is_some();
    unsafe {
        let fd = bpf_map_create(1, c"simple_map".as_ptr(), 4, 4, 1024, null_mut());
        if fd < 0 && !required && matches!(*__errno_location(), 1 | 13 | 38) {
            eprintln!(
                "kernel map unavailable: {}",
                std::io::Error::last_os_error()
            );
            return;
        }
        assert!(fd >= 0, "map: {}", std::io::Error::last_os_error());
        let kernel = OwnedFd::from_raw_fd(fd);
        let code = [
            ins(0x61, 2, 1, 0, 0),
            ins(0x63, 10, 2, -4, 0),
            ins(0x61, 1, 1, 4, 0),
            ins(0x63, 10, 1, -8, 0),
            copy(2, 10),
            add(2, -4),
            copy(3, 10),
            add(3, -8),
            ins(0x18, 1, 1, 0, fd),
            0,
            mov(4, 0),
            call(2),
            EXIT,
        ];
        let (name, license) = (c"target".as_ptr(), c"GPL".as_ptr());
        let p = bpf_prog_load(17, name, license, code.as_ptr(), code.len(), null_mut());
        if p < 0 && !required && *__errno_location() == 1 {
            eprintln!("kernel program load denied");
            return;
        }
        assert!(p >= 0, "load: {}", std::io::Error::last_os_error());
        let target = OwnedFd::from_raw_fd(p);
        let _session = Session::new("");
        let pa = map(3, 10);
        put(pa, 0, target.as_raw_fd());
        (*bpftime_config()).jit_enabled = false;
        assert!((*bpftime_config()).enable_kernel_helper_group);
        let code = vec![
            ins(0x61, 2, 1, 0, 0),
            ins(0x63, 10, 2, -64, 0),
            ins(0x61, 1, 1, 4, 0),
            ins(0x63, 10, 1, -60, 0),
            copy(1, 10),
            add(1, -64),
        ];
        let entry = user_caller(code, pa);
        let c = Collector::new();
        assert_eq!(c.run(entry, &mut [111u32, 222]), 0);
        let mut value = 0;
        assert_eq!(bpf_map_lookup_elem(kernel.as_raw_fd(), &111, &mut value), 0);
        assert_eq!(value, 222);
    }
}

fn sum(fd: i32) -> u64 {
    unsafe {
        let p = bpftime_map_lookup_elem(fd, &0);
        assert!(!p.is_null());
        std::slice::from_raw_parts(p.cast::<u64>(), bpftime_possible_cpus() as usize)
            .iter()
            .sum()
    }
}
fn leaf_code(pc: i32, out: i32) -> Vec<u64> {
    let mut last = lookup(pc, 0).to_vec();
    last.extend([ins(0x15, 0, 0, 9, 0), ins(0x79, 7, 0, 0, 0)]);
    last.extend(lookup(out, 0));
    last.extend([ins(0x15, 0, 0, 1, 0), ins(0xdb, 0, 7, 0, 0)]);
    last.extend([mov(0, 0), EXIT]);
    last
}
fn pipeline(pa: i32, pc: i32, out: i32, n: i32) -> i32 {
    let mut first = vec![copy(6, 1), ins(0x79, 7, 6, 0, 0)];
    store(&mut first, pc, 0, 7);
    first.push(copy(1, 6));
    put(pa, n, prog(c"leaf", 2, &leaf_code(pc, out)));
    if n == 2 {
        put(pa, 1, async_caller(vec![], pa, 2));
    }
    async_caller(first, pa, n.min(1))
}

unsafe fn queued_target(ring: &AsyncRing) -> (i32, u64) {
    (0..ring.capacity)
        .map(|i| &(*bpftime_async_slot(i as i32)).frame)
        .find(|frame| frame.ready.load(Acquire) != 0)
        .map(|frame| (frame.target_prog_fd, frame.target_ticket))
        .expect("pending continuation")
}

#[test]
fn rules_audit_second_hop_and_transitive_invalidation() {
    unsafe {
        let mut rules: [AsyncRule; 16] = zeroed();
        let text = c"#4:2, unwind*:1, entry_prog";
        assert_eq!(bpftime_rs_rules(text.as_ptr(), rules.as_mut_ptr(), 16), 3);
        assert!(rules[0].is_index);
        assert_eq!((rules[0].prog_index, rules[0].nth), (4, 2));
        for (i, name, nth) in [(1, c"unwind*", 1), (2, c"entry_prog", 0)] {
            assert!(!rules[i].is_index);
            let pattern = CStr::from_ptr(rules[i].pattern.as_ptr());
            assert_eq!((pattern, rules[i].nth), (name, nth));
        }
        let audit = |op| bpftime_audit_async_insns([op, EXIT].as_ptr(), 2);
        assert_eq!(audit(call(12)) & 7, 7);
        assert_eq!(audit(mov(0, 42)), 1);
        assert_eq!(audit(0x8d), 0);
        for id in [15, 27, 36, 58, 67, 80, 109, 117, 125, 183, 184, 186, 187] {
            assert_eq!(audit(call(id)) & 1, 0);
        }
        let _s = Session::new("*:2");
        let (pa, out) = (map(3, 8), map(2, 4));
        let pc = map(6, 1);
        let fd = pipeline(pa, pc, out, 2);
        let c = Collector::new();
        let ring = bpftime_async_ring().as_ref().unwrap();
        c.run(fd, &mut 77u64);
        assert_eq!((ring.enqueued.load(Acquire), get(out, 0)), (1, 0));
        assert_eq!(c.poll(true), 1);
        assert_eq!(get(out, 0), 77);
        // A queued continuation must not run a new program at the same fd.
        c.run(fd, &mut 77u64);
        assert_eq!(ring.enqueued.load(Acquire), 2);
        let (leaf, ticket) = queued_target(ring);
        assert_eq!(leaf, *bpftime_map_lookup_elem(pa, &2).cast::<i32>());
        assert_ne!(ticket, 0);
        bpftime_close(leaf);
        let code = leaf_code(pc, out);
        assert_eq!(
            bpftime_progs_create(leaf, code.as_ptr(), code.len(), c"replacement".as_ptr(), 2),
            leaf
        );
        assert_eq!(c.poll(true), 1);
        assert_eq!(get(out, 0), 77);

        put(pa, 5, prog(c"bad", 2, &[call(36), mov(0, 0), EXIT]));
        c.run(fd, &mut 23u64);
        assert_eq!((ring.enqueued.load(Acquire), get(out, 0)), (2, 100));
    }
}

fn count_calls(pc: i32) -> Vec<u64> {
    let mut code = vec![copy(6, 1)];
    increment(&mut code, pc, 0);
    code.push(copy(1, 6));
    code
}
fn counter(pc: i32, name: &CStr) -> i32 {
    let mut code = count_calls(pc);
    code.extend([mov(0, 0), EXIT]);
    prog(name, 2, &code)
}
#[test]
fn entry_offload_and_unmatched_percpu_visibility() {
    let _s = Session::new("async_*");
    let (a, b, pc, pa) = (map(6, 1), map(6, 1), map(6, 1), map(3, 4));
    let count = map(2, 1);
    let mut code = lookup(count, 0).to_vec();
    code.extend([
        ins(0x15, 0, 0, 2, 0),
        mov(3, 1),
        ins(0xdb, 0, 3, 0, 0),
        mov(0, 0),
        EXIT,
    ]);
    let light = prog(c"async_light", 2, &code);
    let asynchronous = counter(a, c"async_counter");
    let sync = counter(b, c"sync_counter");
    let entry = async_caller(count_calls(pc), pa, 0);
    put(pa, 0, prog(c"other", 2, &[mov(0, 7), EXIT]));
    let c = Collector::new();
    let ring = unsafe { bpftime_async_ring().as_ref().unwrap() };
    let drain_stackless = |expected| {
        let mut ready = 0;
        for i in 0..ring.capacity {
            let frame = unsafe { &(*bpftime_async_slot(i as i32)).frame };
            if frame.ready.load(Acquire) != 0 {
                assert_eq!(frame.stack_len, 0);
                ready += 1;
            }
        }
        assert_eq!(ready, expected);
        assert_eq!(c.poll(true), expected);
    };
    c.run(light, &mut [0u64; 32]);
    drain_stackless(1);
    assert_eq!(get(count, 0), 1);
    for _ in 0..12 {
        c.run(asynchronous, &mut 0u64);
    }
    drain_stackless(12);
    assert_eq!(sum(a), 12);
    assert_eq!(ring.enqueued.load(Acquire), 13);
    for _ in 0..100 {
        c.run(sync, &mut 0u64);
        assert_eq!(c.run(entry, &mut 0u64), 7);
    }
    assert_eq!(
        (sum(b), sum(pc), ring.enqueued.load(Acquire)),
        (100, 100, 13)
    );
}

#[test]
fn stack_snapshot_time_and_function_ip() {
    let sp = if cfg!(target_arch = "x86_64") { 19 } else { 31 };
    for rules in ["*:1", "async_*"] {
        let _s = Session::new(rules);
        let out = map(2, 4);
        let mut code = vec![
            ins(0x79, 3, 1, sp * 8, 0),
            copy(1, 10),
            add(1, -16),
            mov(2, 8),
            call(4),
            ins(0x79, 6, 10, -16, 0),
        ];
        store(&mut code, out, 0, 6);
        for (i, id) in [(1, 5), (2, 173), (3, 174)] {
            code.extend([call(id), copy(6, 0)]);
            store(&mut code, out, i, 6);
        }
        code.extend([mov(0, 0), EXIT]);
        let mut fd = prog(c"async_meta", 2, &code);
        if rules == "*:1" {
            let pa = map(3, 4);
            put(pa, 1, fd);
            fd = async_caller(vec![], pa, 1);
        }
        let c = Collector::new();
        let mut regs = [0u64; 32];
        let mut marker = 0x1122334455667788u64;
        regs[sp as usize] = (&raw mut marker) as u64;
        unsafe {
            (*bpftime_callback_state()).ip = 0xdeadbeef;
        }
        c.run(fd, &mut regs);
        unsafe {
            (*bpftime_callback_state()).ip = 0;
        }
        *std::hint::black_box(&mut marker) = 0;
        assert_eq!(get(out, 0), 0);
        assert_eq!(c.poll(true), 1);
        assert_eq!(get(out, 0), 0x1122334455667788);
        assert!(get(out, 1) > 0);
        assert_eq!(get(out, 2), 0xdeadbeef);
    }
}

#[test]
fn saturation_and_concurrent_handoff() {
    let _s = Session::new("*:1");
    let (out, sync) = (map(2, 4), map(6, 1));
    let fd = pipeline(map(3, 8), map(6, 1), out, 0);
    let inc = counter(sync, c"inc");
    let c = Collector::new();
    let ring = unsafe { bpftime_async_ring().as_ref().unwrap() };
    for _ in 0..16 {
        c.run(fd, &mut 1u64);
    }
    for _ in 0..100 {
        c.run(inc, &mut 0u64);
    }
    assert_eq!(sum(sync), 100);
    let fallbacks = ring.sync_fallbacks.load(Acquire);
    pause_ms(50);
    for _ in 0..5 {
        c.run(fd, &mut 5u64);
    }
    assert!(ring.sync_fallbacks.load(Acquire) >= fallbacks + 5);
    assert_eq!(get(out, 0), 25);
    assert_eq!(c.poll(true), 16);
    assert_eq!((ring.dead_skipped.load(Acquire), get(out, 0)), (0, 41));
    let workers = unsafe { bpftime_possible_cpus() }.clamp(1, 8);
    let done = std::sync::atomic::AtomicBool::new(false);
    thread::scope(|s| {
        s.spawn(|| {
            while !done.load(Acquire) {
                if c.poll(true) == 0 {
                    thread::yield_now();
                }
            }
        });
        thread::scope(|w| {
            for _ in 0..workers {
                w.spawn(|| {
                    for mut v in 1..=50u64 {
                        c.run(fd, &mut v);
                    }
                });
            }
        });
        done.store(true, Release);
    });
    while c.poll(true) > 0 {}
    assert_eq!(get(out, 0), 41 + workers as u64 * 1275);
}

#[test]
fn fork_and_owner_death() {
    let _s = Session::new("*:1");
    let (out, pc, pa) = (map(2, 4), map(6, 1), map(3, 8));
    let fd = pipeline(pa, pc, out, 0);
    let c = Collector::new();
    unsafe {
        let ring = bpftime_async_ring().as_ref().unwrap();
        let reopen = || {
            bpftime_destroy_global_shm();
            bpftime_initialize_global_shm(1);
        };
        Child::start(|| {
            reopen();
            Collector::new().run(fd, &mut 1234u64);
        })
        .finish();
        let (leaf, ticket) = queued_target(ring);
        assert_eq!(leaf, *bpftime_map_lookup_elem(pa, &0).cast::<i32>());
        assert_ne!(ticket, 0);
        assert_eq!(c.poll(true), 1);
        assert_eq!(get(out, 0), 1234);
        let lock = |i| {
            let slot = bpftime_async_slot(i);
            assert!(bpftime_shm_lock_try_acquire(&(*slot).lock));
            slot
        };
        drop(Child::stopped(|| {
            reopen();
            lock(0);
            stop();
        }));
        thread::spawn(move || {
            lock(1);
        })
        .join()
        .unwrap();
        for i in [0, 1] {
            bpftime_shm_lock_release(&(*lock(i)).lock);
        }
        let producer = Child::stopped(|| {
            reopen();
            let slot = &mut *lock(0);
            stop();
            let frame = &mut slot.frame;
            frame.ctx_buf[..8].copy_from_slice(&555u64.to_ne_bytes());
            frame.ctx_len = 8;
            frame.target_prog_fd = leaf;
            frame.target_ticket = ticket;
            frame.tail_call_depth = 1;
            frame.executing.store(0, Relaxed);
            *bpftime_map_lookup_elem(pc, &0)
                .cast::<u64>()
                .add((*bpftime_async_ring()).real_ncpu as usize) = 555;
            frame.ready.store(1, Release);
            bpftime_shm_lock_release(&slot.lock);
        });
        pause_ms(250);
        for _ in 0..32 {
            c.run(fd, &mut 10u64);
            c.poll(true);
        }
        assert_eq!(get(out, 0), 1554);
        producer.signal(18);
        producer.finish();
        assert_eq!(c.poll(true), 1);
        assert_eq!(get(out, 0), 2109);
        drop(Child::stopped(|| {
            reopen();
            let frame = &mut (*lock(2)).frame;
            frame.ctx_len = 8;
            frame.target_prog_fd = leaf;
            frame.target_ticket = ticket;
            frame.executing.store(1, Relaxed);
            frame.ready.store(1, Release);
            stop();
        }));
        let dead = ring.dead_skipped.load(Acquire);
        assert_eq!(c.poll(true), 0);
        assert_eq!(ring.dead_skipped.load(Acquire), dead + 1);
        assert_eq!((*bpftime_async_slot(2)).frame.ready.load(Acquire), 0);
        assert_eq!(get(out, 0), 2109);
    }
}
