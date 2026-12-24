// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use bpftime_perf_event::support::*;
use bpftime_runtime::*;
use std::sync::atomic::Ordering::*;
use std::{
    env,
    ffi::CStr,
    ptr::{null, null_mut},
    thread,
};

extern "C" {
    fn bpf_prog_load(ty: i32, name: Name, lic: Name, code: *const u64, n: usize, opts: Ptr) -> i32;
}

// User callers pass a raw handle. Async eligibility needs a map relocation.
fn caller(mut prefix: Vec<u64>, pa: i32, relocation: Option<i32>) -> i32 {
    let map = ins(0x18, 2, u8::from(relocation.is_some()), 0, pa);
    let key = relocation.unwrap_or(0);
    prefix.extend([map, 0, mov(3, key), call(12), mov(0, 0xdead), EXIT]);
    prog(c"entry", 2, &prefix)
}

fn session(jit: bool) -> Session {
    let session = Session::new("");
    unsafe { (*bpftime_config()).jit_enabled = jit };
    session
}

#[test]
fn user_tail_calls_and_thread_local_slots() {
    let _session = session(false);
    assert!(bpftime_async_ring().is_null());
    assert_eq!(bpftime_vcpu_slot_count(), bpftime_possible_cpus());
    let pa = map(3, 4);
    assert_eq!(map_type(pa), PROG_ARRAY);
    let targets = [0, 1].map(|i| {
        let fd = prog(c"target", 1, &[mov(0, 0x1234), EXIT]);
        put(pa, i, fd);
        fd
    });
    let entry = caller(vec![], pa, None);
    let c = Collector::default();
    assert_eq!(c.run(entry, &mut 0u32), 0x1234);
    let start = std::sync::Barrier::new(2);
    let check = |i: usize| {
        let key = i as i32;
        let slot = element(pa, key);
        start.wait();
        for _ in 0..1000 {
            assert_eq!(element(pa, key), slot);
            assert_eq!(unsafe { slot.cast::<i32>().as_ref() }, Some(&targets[i]));
        }
    };
    with_workers(targets.len(), check, || {});
    let missing = |key: i32, expected| {
        let mut err = 0;
        let k = (&raw const key).cast();
        assert!(preserves_errno(|| unsafe { bpftime_map_lookup(pa, k, &mut err) }).is_null());
        assert_eq!(err, expected);
    };
    missing(4, -22);
    missing(2, -2);
    unsafe { bpftime_close(targets[0]) };
    assert!(element(pa, 0).is_null());
    missing(0, -2);
    delete(pa, 1);
    missing(1, -2);
}

#[test]
fn bounded_entry_alias_and_replacement_contexts() {
    let _session = session(false);
    let pa = map(3, 4);
    let entry = caller(vec![], pa, None);
    let alias = caller(vec![add(1, 4)], pa, None);
    let mut code = vec![mov(6, 0x41424344)];
    code.extend([-64, -4].map(|off| ins(0x63, 10, 6, off, 0)));
    code.extend([copy(1, 10), add(1, -64)]);
    let replacement = caller(code, pa, None);
    let [word, padding, end, alias_padding] =
        [0, 8, 60, 4].map(|off| prog(c"read", 1, &[ins(0x61, 0, 1, off, 0), EXIT]));
    let c = Collector::default();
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
    let code = [ins(0x79, 0, 1, 248, 0), ins(0x62, 1, 0, 0, 0x1357), EXIT];
    put(pa, 0, prog(c"large", 7, &code));
    for jit in [false, true] {
        unsafe {
            let config = bpftime_config();
            (*config).jit_enabled = jit;
            let p = c.program(entry);
            assert_eq!(bpftime_rs_prog_unload(p, false), 0);
            let name = (*config).vm_name.as_ptr();
            let vm = if jit { name } else { null() };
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
        let _session = session(jit);
        let pa = map(3, 4);
        // Decrement remaining hops, increment completed hops, then tail call.
        let mut hop = vec![ins(0x79, 6, 1, 0, 0), ins(0x15, 6, 0, 10, 0)];
        hop.extend([add(6, -1), ins(0x7b, 1, 6, 0, 0)]);
        hop.extend([ins(0x79, 7, 1, 8, 0), add(7, 1), ins(0x7b, 1, 7, 8, 0)]);
        hop.extend([mov(2, pa), mov(3, 0), call(12), mov(0, -1), EXIT]);
        hop.extend([ins(0x79, 0, 1, 8, 0), EXIT]);
        let chain = prog(c"chain", 7, &hop);
        let c = Collector::default();
        put(pa, 0, chain);
        let sample = PerfSample {
            pid: std::process::id() as i32,
            ..Default::default()
        };
        for (limit, ptr) in [(32, null()), (128, &sample as *const _)] {
            for (hops, expected) in [(limit, limit), (limit + 1, u64::MAX)] {
                let mut ctx = [0u64; 10];
                ctx[0] = hops;
                unsafe { (*helper_tls()).sample = ptr };
                assert_eq!((c.run(chain, &mut ctx), ctx[1]), (expected, hops));
            }
            unsafe { (*helper_tls()).sample = null() };
        }
    }
}

#[test]
fn kernel_target() {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    let required = env::var_os("BPFTIME_CI_REQUIRE_KERNEL_TAILCALL").is_some();
    let kernel = match kernel_map(1, c"simple_map", 1024, 0) {
        Err(e) if !required && matches!(e.raw_os_error(), Some(1 | 13 | 38)) => {
            eprintln!("kernel map unavailable: {e}");
            return;
        }
        result => result.unwrap(),
    };
    let pair = |key, value| {
        let mut code = vec![ins(0x61, 2, 1, 0, 0), ins(0x63, 10, 2, key, 0)];
        code.extend([ins(0x61, 1, 1, 4, 0), ins(0x63, 10, 1, value, 0)]);
        code
    };
    let mut code = pair(-4, -8);
    code.extend([copy(2, 10), add(2, -4), copy(3, 10), add(3, -8)]);
    let load_map = ins(0x18, 1, 1, 0, kernel.as_raw_fd());
    code.extend([load_map, 0, mov(4, 0), call(2), EXIT]);
    let (name, license) = (c"target".as_ptr(), c"GPL".as_ptr());
    let p = unsafe { bpf_prog_load(17, name, license, code.as_ptr(), code.len(), null_mut()) };
    if p < 0 && !required && unsafe { *__errno_location() } == 1 {
        eprintln!("kernel program load denied");
        return;
    }
    assert!(p >= 0, "load: {}", std::io::Error::last_os_error());
    let target = unsafe { OwnedFd::from_raw_fd(p) };
    let _session = session(false);
    let pa = map(3, 10);
    put(pa, 0, target.as_raw_fd());
    assert!(unsafe { (*bpftime_config()).enable_kernel_helper_group });
    let mut code = pair(-64, -60);
    code.extend([copy(1, 10), add(1, -64)]);
    let entry = caller(code, pa, None);
    let c = Collector::default();
    assert_eq!(c.run(entry, &mut [111u32, 222]), 0);
    assert_eq!(unsafe { kernel_value(&kernel, 111) }, 222);
}

fn sum(fd: i32) -> u64 {
    let p = element(fd, 0).cast::<u64>();
    assert!(!p.is_null());
    let cpus = bpftime_possible_cpus() as usize;
    unsafe { std::slice::from_raw_parts(p, cpus) }.iter().sum()
}
fn leaf_code(pc: i32, out: i32) -> Vec<u64> {
    let mut last = lookup(pc, 0).to_vec();
    last.extend([ins(0x15, 0, 0, 9, 0), ins(0x79, 7, 0, 0, 0)]);
    last.extend(lookup(out, 0));
    last.extend([ins(0x15, 0, 0, 1, 0), ins(0xdb, 0, 7, 0, 0)]);
    last.extend([mov(0, 0), EXIT]);
    last
}
fn pipeline(n: i32) -> (i32, i32, i32, i32) {
    let (pa, pc, out) = (map(3, 8), map(6, 1), map(2, 4));
    let mut first = vec![copy(6, 1), ins(0x79, 7, 6, 0, 0)];
    store(&mut first, pc, 0, 7);
    first.push(copy(1, 6));
    put(pa, n, prog(c"leaf", 2, &leaf_code(pc, out)));
    if n == 2 {
        put(pa, 1, caller(vec![], pa, Some(2)));
    }
    (caller(first, pa, Some(n.min(1))), pa, pc, out)
}

fn queued(ring: &AsyncRing) -> impl Iterator<Item = &AsyncFrame> {
    let ptr = std::ptr::from_ref(ring).cast_mut();
    (0..ring.capacity)
        .map(move |i| unsafe { &ring_slot(ptr, i as i32).as_ref().unwrap().frame })
        .filter(|f| f.ready.load(Acquire) != 0)
}

fn queued_target(ring: &AsyncRing, pa: i32, key: i32) -> (i32, u64) {
    let f = queued(ring).next().expect("pending continuation");
    let ptr = element(pa, key).cast::<i32>();
    assert_eq!(unsafe { ptr.as_ref() }, Some(&f.target_prog_fd));
    assert_ne!(f.target_ticket, 0);
    (f.target_prog_fd, f.target_ticket)
}

#[test]
fn rules_audit_second_hop_and_transitive_invalidation() {
    let text = c"#4:2, unwind*:1, entry_prog";
    let rules: Vec<_> = async_rules(text.to_bytes()).collect();
    assert_eq!(rules.len(), 3);
    assert!(rules[0].is_index);
    assert_eq!((rules[0].prog_index, rules[0].nth), (4, 2));
    for (i, name, nth) in [(1, c"unwind*", 1), (2, c"entry_prog", 0)] {
        assert!(!rules[i].is_index);
        let pattern = unsafe { CStr::from_ptr(rules[i].pattern.as_ptr()) };
        assert_eq!((pattern, rules[i].nth), (name, nth));
    }
    let audit = |op| audit_async(&[op, EXIT]);
    assert_eq!(audit(call(12)) & 7, 7);
    assert_eq!(audit(mov(0, 42)), 1);
    assert_eq!(audit(0x8d), 0);
    for id in [15, 27, 36, 58, 67, 80, 109, 117, 125, 183, 184, 186, 187] {
        assert_eq!(audit(call(id)) & 1, 0);
    }
    let session = Session::new("*:2");
    let (fd, pa, pc, out) = pipeline(2);
    let (c, ring) = (Collector::default(), session.ring());
    c.run(fd, &mut 77u64);
    assert_eq!((ring.enqueued.load(Acquire), get(out, 0)), (1, 0));
    assert_eq!(c.poll(true), 1);
    assert_eq!(get(out, 0), 77);
    // A queued continuation must not run a new program at the same fd.
    c.run(fd, &mut 77u64);
    assert_eq!(ring.enqueued.load(Acquire), 2);
    let (leaf, _) = queued_target(ring, pa, 2);
    unsafe { bpftime_close(leaf) };
    let code = leaf_code(pc, out);
    assert_eq!(prog_at(leaf, c"replacement", 2, &code), leaf);
    assert_eq!(c.poll(true), 1);
    assert_eq!(get(out, 0), 77);

    put(pa, 5, prog(c"bad", 2, &[call(36), mov(0, 0), EXIT]));
    c.run(fd, &mut 23u64);
    assert_eq!((ring.enqueued.load(Acquire), get(out, 0)), (2, 100));
}

fn count_calls(pc: i32) -> Vec<u64> {
    let mut code = vec![copy(6, 1)];
    increment(&mut code, pc, 0);
    code.push(copy(1, 6));
    code
}
fn counter(pc: i32, name: &CStr) -> i32 {
    returning_zero(name, 2, count_calls(pc))
}
#[test]
fn entry_offload_and_unmatched_percpu_visibility() {
    let session = Session::new("async_*");
    let (a, b, pc, pa) = (map(6, 1), map(6, 1), map(6, 1), map(3, 4));
    let count = map(2, 1);
    let mut code = lookup(count, 0).to_vec();
    code.extend([ins(0x15, 0, 0, 2, 0), mov(3, 1), ins(0xdb, 0, 3, 0, 0)]);
    let light = returning_zero(c"async_light", 2, code);
    let asynchronous = counter(a, c"async_counter");
    let sync = counter(b, c"sync_counter");
    let entry = caller(count_calls(pc), pa, Some(0));
    put(pa, 0, prog(c"other", 2, &[mov(0, 7), EXIT]));
    let (c, ring) = (Collector::default(), session.ring());
    let drain_stackless = |expected| {
        let ready = queued(ring).inspect(|f| assert_eq!(f.stack_len, 0)).count();
        assert_eq!(ready, expected);
        assert_eq!(c.poll(true), expected);
    };
    c.run(light, &mut [0u64; 32]);
    drain_stackless(1);
    assert_eq!(get(count, 0), 1);
    c.repeat(asynchronous, 12, 0);
    drain_stackless(12);
    assert_eq!(sum(a), 12);
    assert_eq!(ring.enqueued.load(Acquire), 13);
    for _ in 0..100 {
        c.run(sync, &mut 0u64);
        assert_eq!(c.run(entry, &mut 0u64), 7);
    }
    assert_eq!((sum(b), sum(pc)), (100, 100));
    assert_eq!(ring.enqueued.load(Acquire), 13);
}

#[test]
fn stack_snapshot_time_and_function_ip() {
    let sp = if cfg!(target_arch = "x86_64") { 19 } else { 31 };
    for rules in ["*:1", "async_*"] {
        let _session = Session::new(rules);
        let out = map(2, 4);
        let mut code = vec![ins(0x79, 3, 1, sp * 8, 0), copy(1, 10), add(1, -16)];
        code.extend([mov(2, 8), call(4), ins(0x79, 6, 10, -16, 0)]);
        store(&mut code, out, 0, 6);
        for (i, id) in [(1, 5), (2, 173), (3, 174)] {
            code.extend([call(id), copy(6, 0)]);
            store(&mut code, out, i, 6);
        }
        let mut fd = returning_zero(c"async_meta", 2, code);
        if rules == "*:1" {
            let pa = map(3, 4);
            put(pa, 1, fd);
            fd = caller(vec![], pa, Some(1));
        }
        let c = Collector::default();
        let mut regs = [0u64; 32];
        let mut marker = 0x1122334455667788u64;
        regs[sp as usize] = (&raw mut marker) as u64;
        let state = bpftime_callback_state();
        unsafe { (*state).ip = 0xdeadbeef };
        c.run(fd, &mut regs);
        unsafe { (*state).ip = 0 };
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
    let session = Session::new("*:1");
    let sync = map(6, 1);
    let (fd, _, _, out) = pipeline(0);
    let inc = counter(sync, c"inc");
    let (c, ring) = (Collector::default(), session.ring());
    c.repeat(fd, 16, 1);
    c.repeat(inc, 100, 0);
    assert_eq!(sum(sync), 100);
    let fallbacks = ring.sync_fallbacks.load(Acquire);
    pause_ms(50);
    c.repeat(fd, 5, 5);
    assert!(ring.sync_fallbacks.load(Acquire) >= fallbacks + 5);
    assert_eq!(get(out, 0), 25);
    assert_eq!(c.poll(true), 16);
    assert_eq!((ring.dead_skipped.load(Acquire), get(out, 0)), (0, 41));
    let workers = bpftime_possible_cpus().clamp(1, 8);
    let produce = |_| {
        for mut v in 1..=50u64 {
            c.run(fd, &mut v);
        }
    };
    let done = std::sync::atomic::AtomicBool::new(false);
    thread::scope(|s| {
        s.spawn(|| {
            while !done.load(Acquire) {
                if c.poll(true) == 0 {
                    thread::yield_now();
                }
            }
        });
        with_workers(workers as usize, produce, || {});
        done.store(true, Release);
    });
    while c.poll(true) > 0 {}
    assert_eq!(get(out, 0), 41 + workers as u64 * 1275);
}

#[test]
fn fork_and_owner_death() {
    let session = Session::new("*:1");
    let (fd, pa, pc, out) = pipeline(0);
    let (c, ring) = (Collector::default(), session.ring());
    let reopen = || unsafe {
        bpftime_destroy_global_shm();
        assert_eq!(bpftime_mode(), 0);
        assert!(state_mapping().is_none());
        bpftime_initialize_global_shm(1);
    };
    Child::start(|| {
        reopen();
        Collector::default().run(fd, &mut 1234u64);
    })
    .finish();
    let (leaf, ticket) = queued_target(ring, pa, 0);
    assert_eq!(c.poll(true), 1);
    assert_eq!(get(out, 0), 1234);
    let lock = |i| {
        let slot = ring_slot(bpftime_async_ring(), i);
        assert!(unsafe { bpftime_shm_lock_try_acquire(&(*slot).lock) });
        slot
    };
    drop(Child::stopped(|| {
        reopen();
        lock(0);
        stop();
    }));
    let owner = thread::spawn(move || {
        lock(1);
    });
    owner.join().unwrap();
    for i in [0, 1] {
        unsafe { (*lock(i)).lock.release() };
    }
    let prepare = |frame: &mut AsyncFrame, executing| {
        frame.ctx_len = 8;
        frame.target_prog_fd = leaf;
        frame.target_ticket = ticket;
        frame.executing.store(executing, Relaxed);
    };
    let producer = Child::stopped(|| {
        reopen();
        let slot = unsafe { &mut *lock(0) };
        stop();
        let frame = &mut slot.frame;
        frame.ctx_buf[..8].copy_from_slice(&555u64.to_ne_bytes());
        prepare(frame, 0);
        frame.tail_call_depth = 1;
        let values = element(pc, 0).cast_mut().cast::<u64>();
        unsafe { values.add(session.ring().real_ncpu as usize).write(555) };
        frame.ready.store(1, Release);
        unsafe { slot.lock.release() };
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
        let frame = unsafe { &mut (*lock(2)).frame };
        prepare(frame, 1);
        frame.ready.store(1, Release);
        stop();
    }));
    let dead = ring.dead_skipped.load(Acquire);
    assert_eq!(c.poll(true), 0);
    assert_eq!(ring.dead_skipped.load(Acquire), dead + 1);
    let slot = ring_slot(bpftime_async_ring(), 2);
    let frame = unsafe { &slot.as_ref().expect("async ring slot").frame };
    assert_eq!(frame.ready.load(Acquire), 0);
    assert_eq!(get(out, 0), 2109);
}
