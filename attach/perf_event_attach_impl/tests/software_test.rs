// SPDX-License-Identifier: MIT
include!("../../base_attach_impl/test/support.rs");
use std::{
    collections::BTreeSet,
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    time::Instant,
};

extern "C" {
    fn bpf_obj_get_info_by_fd(fd: i32, info: Ptr, n: &mut u32) -> i32;
    fn sched_getaffinity(pid: i32, n: usize, set: *mut u64) -> i32;
    fn sched_setaffinity(pid: i32, n: usize, set: *const u64) -> i32;
    fn getpagesize() -> i32;
    fn mmap(addr: Ptr, n: usize, prot: i32, flags: i32, fd: i32, offset: usize) -> Ptr;
    fn munmap(addr: Ptr, n: usize) -> i32;
    fn gettid() -> i32;
    fn syscall(n: i64, ...) -> i64;
}

fn event(cpu: i32) -> i32 {
    let fd = unsafe { bpftime_add_software_perf_event_at(-1, cpu, 0, 0) };
    assert!(fd >= 0 && !bpftime_perf_data(fd).is_null());
    fd
}
fn page() -> usize {
    unsafe { getpagesize() as usize }
}
fn buffer(fd: i32, len: usize, expected: i32) -> Ptr {
    unsafe {
        let mut err = 0;
        *__errno_location() = 33;
        let p = bpftime_get_software_perf_event_raw_buffer(fd, page() + len, &mut err);
        assert_eq!(
            (p.is_null(), err, *__errno_location()),
            (expected != 0, expected, 33)
        );
        p
    }
}
fn write(fd: i32, a: u32, b: u32) -> i32 {
    unsafe { bpftime_perf_event_output(fd, [a, b].as_ptr().cast(), 8) }
}
// perf_event_mmap_page has data_head and data_tail at offsets 1024 and 1032.
unsafe fn head(p: Ptr) -> *mut u64 {
    p.add(1024).cast()
}
unsafe fn records(p: Ptr, size: usize) -> (Vec<(u32, u32)>, u64) {
    let mut offset = *head(p).add(1);
    let end = *head(p);
    let mut samples = vec![];
    let mut lost = 0;
    while offset < end {
        let start = offset as usize % size;
        let word = |i| p.add(page() + (start + i) % size).cast::<u32>().read();
        assert_eq!(start % 8, 0);
        let len = word(4) >> 16;
        match word(0) {
            2 => {
                assert_eq!(len, 32);
                let count = word(16) as u64 | ((word(20) as u64) << 32);
                assert!(count > 0);
                lost += count;
            }
            9 => {
                assert_eq!((len, word(8)), (24, 12));
                samples.push((word(12), word(16)));
            }
            other => panic!("record type {other}"),
        }
        offset += len as u64;
    }
    assert_eq!(offset, end);
    (samples, lost)
}

#[test]
fn concurrent_nonblocking_producers_and_size_limit() {
    let _s = Session::new("");
    let fd = event(0);
    let p = buffer(fd, 1 << 20, 0);
    let start = std::sync::Barrier::new(4);
    let before = bpftime_shm_lock_trylock_skips();
    let accepted = thread::scope(|s| {
        let produce = |i| {
            start.wait();
            (0..256)
                .filter_map(|j| match write(fd, i, j) {
                    0 => Some((i, j)),
                    -16 => None,
                    rc => panic!("write: {rc}"),
                })
                .collect::<Vec<_>>()
        };
        let workers = [0, 1, 2, 3].map(|i| s.spawn(move || produce(i)));
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect::<BTreeSet<_>>()
    });
    unsafe {
        let perf = bpftime_perf_data(fd);
        let pending = (*perf).lost_records;
        let (samples, lost) = records(p, 1 << 20);
        let busy = 1024 - accepted.len() as u64;
        assert!(bpftime_ready(fd) && !accepted.is_empty());
        assert_eq!(bpftime_shm_lock_trylock_skips() - before, busy);
        assert_eq!(lost + pending, busy);
        assert_eq!(samples.len(), accepted.len());
        assert_eq!(samples.into_iter().collect::<BTreeSet<_>>(), accepted);
        let data = [0u8; 65517];
        let prev = *head(p);
        assert_eq!(bpftime_perf_event_output(fd, data.as_ptr(), 65516), 0);
        assert!(bpftime_ready(fd));
        assert_eq!(
            (*head(p) - prev, (*perf).lost_records),
            (65528 + 32 * u64::from(pending > 0), 0)
        );
        *__errno_location() = 33;
        assert_eq!(bpftime_perf_event_output(fd, data.as_ptr(), 65517), -7);
        assert_eq!(*__errno_location(), 33);
    }
}

#[test]
fn wrapped_and_shared_mappings() {
    let s = Session::new("");
    let fd = event(0);
    unsafe {
        assert_eq!(write(fd, 0, 0), 0);
        assert!(!bpftime_ready(fd));
        let p = buffer(fd, 64, 0);
        for i in 0..4 {
            assert_eq!(write(fd, 1, i), 0);
            assert!(bpftime_ready(fd));
            assert_eq!(records(p, 64), (vec![(1, i)], 0));
            *head(p).add(1) = *head(p);
        }
        let fd = event(0);
        let meta = bpftime_perf_data(fd);
        assert_eq!((*meta).mapping.len, 0);
        let p = buffer(fd, 2 * page(), 0);
        assert_eq!(p as usize % page(), 0);
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(format!("/dev/shm/{}", s.0.to_str().unwrap()))
            .unwrap();
        let offset = (*meta).mapping.offset;
        let alias = mmap(null_mut(), 3 * page(), 3, 1, file.as_raw_fd(), offset);
        assert_ne!(alias as isize, -1);
        *head(p) = 99;
        assert_eq!(*head(alias), 99);
        *head(alias).add(1) = 77;
        assert_eq!(*head(p).add(1), 77);
        *p.add(page()) = 0x35;
        assert_eq!(munmap(alias, 3 * page()), 0);
        buffer(fd, 4 * page(), -22);
        assert_eq!(buffer(fd, 2 * page(), 0), p);
        assert_eq!((*meta).mapping.len, 3 * page());
        assert_eq!((*head(p), *head(p).add(1), *p.add(page())), (99, 77, 0x35));
    }
}

#[test]
fn exhausted_shared_memory() {
    env::set_var("BPFTIME_SHM_MEMORY_MB", "1");
    env::set_var("BPFTIME_MAX_FD_COUNT", "128");
    let _s = Session::new("");
    env::remove_var("BPFTIME_SHM_MEMORY_MB");
    env::remove_var("BPFTIME_MAX_FD_COUNT");
    buffer(event(0), 2 << 20, -12);
}

#[test]
fn fork_skips_contention_and_recovers_dead_writer() {
    let _s = Session::new("");
    let fd = event(0);
    let p = buffer(fd, 65536, 0);
    unsafe {
        let perf = bpftime_perf_data(fd);
        let lock = &raw const (*perf).write_lock;
        assert_eq!(bpftime_shm_lock_acquire(lock, true), 0);
        let before = bpftime_shm_lock_trylock_skips();
        *__errno_location() = 33;
        assert_eq!(write(fd, 0, 0), -16);
        assert_eq!(*__errno_location(), 33);
        assert_eq!(bpftime_shm_lock_trylock_skips() - before, 1);
        assert_eq!((*perf).lost_records, 1);
        bpftime_shm_lock_release(lock);
        assert_eq!(write(fd, 1, 10), 0);
        assert_eq!((*perf).lost_records, 0);
        Child::start(|| assert_eq!(write(fd, 2, 20), 0)).finish();
        drop(Child::stopped(|| {
            assert_eq!(bpftime_shm_lock_acquire(lock, true), 0);
            stop();
        }));
        assert_eq!(write(fd, 3, 30), 0);
        assert!(bpftime_ready(fd));
        assert_eq!(buffer(fd, 65536, 0), p);
        let tail = *head(p).add(1);
        assert_eq!(*head(p) - tail, 32 + 3 * 24);
        assert_eq!(*p.add(page() + tail as usize % 65536).cast::<u32>(), 2);
        assert_eq!(records(p, 65536), (vec![(1, 10), (2, 20), (3, 30)], 1));
        assert_eq!(bpftime_shm_lock_acquire(lock, true), 0);
        assert!(bpftime_ready(fd));
        assert_eq!((*perf).mapping.len, page() + 65536);
        assert_eq!(buffer(fd, 65536, 0), p);
        buffer(fd, 131072, -22);
        bpftime_shm_lock_release(lock);
    }
}

#[test]
fn helper_preserves_affinity_and_errno() {
    let _s = Session::new("");
    let data = [0u8; 65535];
    unsafe {
        let output = |fd: i32, n| bpf_perf_event_output(0, fd as u64, 0, data.as_ptr() as u64, n);
        let affinity = || {
            let mut mask = [0u64; 16];
            assert_eq!(sched_getaffinity(0, 128, mask.as_mut_ptr()), 0);
            mask
        };
        let before = affinity();
        assert_eq!(output(-1, 4), u64::MAX);
        assert_eq!(affinity(), before);
        let mut nonzero = before;
        nonzero[0] &= !1;
        if nonzero.iter().any(|&v| v != 0) {
            assert_eq!(sched_setaffinity(0, 128, nonzero.as_ptr()), 0);
            let rc = output(map(4, 1), 4);
            let after = affinity();
            assert_eq!(sched_setaffinity(0, 128, before.as_ptr()), 0);
            assert_eq!((rc, after), (u64::MAX, nonzero));
        }
        let fd = map(4, 1024);
        let pe = event(0);
        buffer(pe, page(), 0);
        for i in 0..1024 {
            if before[i / 64] & (1 << (i % 64)) != 0 {
                put(fd, i as i32, pe);
            }
        }
        assert_eq!(output(fd, 65535), u64::MAX);
        let lock = &raw const (*bpftime_perf_data(pe)).write_lock;
        assert_eq!(bpftime_shm_lock_acquire(lock, true), 0);
        assert_eq!(output(fd, 1), u64::MAX);
        bpftime_shm_lock_release(lock);
        assert_eq!(output(fd, 4), 0);
        assert_eq!(affinity(), before);
        let k = bpf_map_create(4, c"perf".as_ptr(), 4, 4, 1, null_mut());
        let kernel = (k >= 0).then(|| OwnedFd::from_raw_fd(k));
        let mut info = [0u64; 32];
        if let Some(k) = &kernel {
            assert_eq!(
                bpf_obj_get_info_by_fd(k.as_raw_fd(), info.as_mut_ptr().cast(), &mut 256),
                0
            );
        }
        let shared = map_with_id(1004, 1, (info[0] >> 32) as u32);
        let broken = map(1004, 1);
        for (fd, n, err) in [(-1, 16, -22), (shared, 449, -7), (broken, 16, -1)] {
            *__errno_location() = 33;
            assert_eq!(bpftime_shared_perf_event_output(fd, data.as_ptr(), n), err);
            assert_eq!(*__errno_location(), 33);
        }
        assert_eq!(output(shared, 449), u64::MAX);
        assert_eq!(*__errno_location(), 33);
    }
}

#[test]
fn sample_routes_task_stack_and_remote_memory_helpers() {
    let _s = Session::new("");
    let stack = 0x8877665544332211u64;
    let mut sample = PerfSample {
        pid: std::process::id() as i32,
        tid: unsafe { gettid() },
        fsbase: 0x7f1234567800,
        stack_rsp: 0x7fff00001000,
        stack_data: (&raw const stack).cast(),
        stack_len: 8,
        ..unsafe { zeroed() }
    };
    unsafe {
        (*bpftime_tls_state()).sample = &sample;
        let tp_offset = bpftime_get_current_task_tpbase_offset() as usize;
        let task = bpftime_get_current_task(0, 0, 0, 0, 0) as usize;
        assert_ne!(task, 0);
        for (src, val) in [(task + tp_offset, sample.fsbase), (sample.stack_rsp, stack)] {
            let mut out = 0u64;
            assert_eq!(bpftime_probe_read((&raw mut out) as usize, 8, src, 0, 0), 0);
            assert_eq!(out, val);
        }
        let mut text = [0u8; 32];
        let target = c"hello_override_str";
        let dst = text.as_mut_ptr() as usize;
        let n = bpf_probe_read_str(dst, text.len(), target.as_ptr() as u64, 0, 0);
        assert_eq!(n, target.count_bytes() as i64 + 1);
        assert_eq!(CStr::from_bytes_until_nul(&text).unwrap(), target);
        (*bpftime_tls_state()).sample = null();
    }
    let out = map(2, 3);
    let mut host = 0x1122334455667788u64;
    let addr = (&raw mut host) as usize;
    let load = |r, v: usize| {
        [
            ins(0x18, r, 0, 0, v as i32),
            (v as u64) & 0xffff_ffff_0000_0000,
        ]
    };
    let mut code = vec![ins(0x7a, 10, 0, -16, 0)];
    code.extend(load(1, addr));
    code.extend([copy(2, 10), add(2, -16), mov(3, 8), call(36), copy(6, 0)]);
    store(&mut code, out, 0, 6);
    for (key, src) in [(1, addr), (2, sample.stack_rsp)] {
        code.extend([copy(1, 10), add(1, -16), mov(2, 8)]);
        code.extend(load(3, src));
        let result = if key == 1 {
            copy(6, 0)
        } else {
            ins(0x79, 6, 10, -16, 0)
        };
        code.extend([call(113), result]);
        store(&mut code, out, key, 6);
    }
    code.extend([mov(0, 0), EXIT]);
    let fd = prog(c"safety", 7, &code);
    let c = Collector::new();
    sample.pid = i32::MAX;
    unsafe {
        (*bpftime_tls_state()).sample = &sample;
    }
    c.run(fd, &mut ());
    unsafe {
        (*bpftime_tls_state()).sample = null();
    }
    assert_eq!(host, 0x1122334455667788);
    assert_eq!(
        [0, 1, 2].map(|i| get(out, i) as i64),
        [-1, -14, stack as i64]
    );
}

#[test]
#[cfg(target_arch = "x86_64")]
fn thread_bases_in_anonymous_and_named_mappings() {
    use std::os::unix::net::UnixDatagram;
    let _s = Session::new("");
    for (workers, named) in [(16, false), (4, true)] {
        let (rx, tx) = UnixDatagram::pair().unwrap();
        let child = Child::start(|| {
            let report = move || unsafe {
                let fs: usize;
                core::arch::asm!("mov {}, fs:[0]", out(reg) fs);
                let mut ok = !named;
                if named {
                    for line in std::fs::read_to_string("/proc/self/maps").unwrap().lines() {
                        let (lo, hi) = line.split_once(' ').unwrap().0.split_once('-').unwrap();
                        let lo = usize::from_str_radix(lo, 16).unwrap();
                        let hi = usize::from_str_radix(hi, 16).unwrap();
                        if (lo..hi).contains(&fs) {
                            ok =
                                syscall(157, 0x53564d41, 0, lo, hi - lo, c"tls test".as_ptr()) == 0;
                            break;
                        }
                    }
                }
                let tid = gettid();
                tx.send(format!("{tid} {}", if ok { fs } else { 0 }).as_bytes())
                    .unwrap();
            };
            thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| {
                        report();
                        thread::park();
                    });
                }
                report();
                thread::park();
            });
        });
        rx.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        // Resolve only after every worker has published its mapping. The
        // sampler caches the whole process scan on the first lookup.
        let mut threads = Vec::new();
        for _ in 0..=workers {
            let mut msg = [0; 64];
            let n = rx.recv(&mut msg).unwrap();
            let (tid, fs) = str::from_utf8(&msg[..n]).unwrap().split_once(' ').unwrap();
            threads.push((tid.parse::<i32>().unwrap(), fs.parse::<u64>().unwrap()));
        }
        let c = Collector::new();
        for (tid, fs) in threads {
            if named && fs == 0 {
                eprintln!("anonymous mapping names unavailable");
                return;
            }
            assert_eq!(
                unsafe { bpftime_perf_event_tls(c.sampler, child.0, tid) },
                fs
            );
        }
    }
}

fn counting(main: bool) -> (i32, i32) {
    let fd = map(2, 4);
    // Record count and pid/tid, then either main-thread count or first/last time.
    let mut code = vec![call(14), copy(6, 0), call(5), copy(7, 0)];
    increment(&mut code, fd, 0);
    store(&mut code, fd, 1, 6);
    if main {
        code.extend([
            ins(0xbc, 4, 6, 0, 0),
            copy(3, 6),
            ins(0x77, 3, 0, 0, 32),
            ins(0x5d, 4, 3, 10, 0),
        ]);
        increment(&mut code, fd, 2);
    } else {
        code.extend(lookup(fd, 2));
        code.extend([
            ins(0x15, 0, 0, 3, 0),
            ins(0x79, 3, 0, 0, 0),
            ins(0x55, 3, 0, 1, 0),
            ins(0x7b, 0, 7, 0, 0),
        ]);
        store(&mut code, fd, 3, 7);
    }
    code.extend([mov(0, 0), EXIT]);
    (fd, prog(c"count", 7, &code))
}
fn subscribe(child: &Child, rate: u64, program: i32, cpu: i32) -> i32 {
    let fd = event(cpu);
    unsafe {
        let rc = bpftime_configure_software_perf_event(fd, rate, true, child.0, true);
        assert_eq!(rc, 0);
        assert!(bpftime_attach_perf_to_bpf(fd, program) >= 0);
    }
    fd
}
fn ticks(c: &Collector, n: usize, ms: u64) {
    for _ in 0..n {
        c.poll(false);
        pause_ms(ms);
    }
}
fn target(workers: usize, busy: bool) -> Child {
    let child = Child::stopped(|| {
        fn spin() -> ! {
            let data = std::hint::black_box([1u64; 2048]);
            let mut v = 0;
            loop {
                v = std::hint::black_box(v + data[v as usize % 2048]);
            }
        }
        let extra = busy && workers > 0;
        let ready = std::sync::Barrier::new(workers + 1 + usize::from(extra));
        thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    ready.wait();
                    thread::park();
                });
            }
            if extra {
                s.spawn(|| {
                    ready.wait();
                    spin()
                });
            }
            ready.wait();
            stop();
            if busy {
                spin();
            }
            thread::park();
        });
    });
    child.signal(18);
    pause_ms(80);
    child
}

#[test]
fn wall_clock_subscription_replacement_and_independent_rates() {
    let _s = Session::new("");
    let a = target(0, false);
    let b = target(0, false);
    let (old, program) = counting(false);
    let fd = subscribe(&a, 50, program, 0);
    let c = Collector::new();
    ticks(&c, 25, 10);
    assert!(get(old, 0) >= 5);
    assert_eq!(unsafe { set_event_enabled(fd, false) }, 0);
    ticks(&c, 1, 10);
    let frozen = get(old, 0);
    let (replacement, p) = counting(false);
    let fd = subscribe(&a, 50, p, 0);
    ticks(&c, 10, 10);
    assert_eq!(get(old, 0), frozen);
    assert!(get(replacement, 0) >= 1);
    assert_eq!(unsafe { set_event_enabled(fd, false) }, 0);
    let (slow, p) = counting(false);
    let (fast, q) = counting(false);
    subscribe(&a, 1, p, 0);
    subscribe(&b, 20, q, 0);
    let start = Instant::now();
    ticks(&c, 120, 10);
    let (slow, fast) = (get(slow, 0), get(fast, 0));
    assert_eq!(get(old, 0), frozen);
    assert!((1..=start.elapsed().as_secs() + 2).contains(&slow));
    assert!(fast >= 16 && fast >= 3 * slow);
}

#[test]
fn wall_clock_prioritizes_main_thread() {
    let _s = Session::new("");
    let child = target(511, false);
    let (out, p) = counting(true);
    subscribe(&child, 100, p, 0);
    ticks(&Collector::new(), 40, 15);
    let (total, main) = (get(out, 0), get(out, 2));
    assert!(
        main >= 30 && total >= main + 32 && total <= main * 32,
        "{main}/{total}"
    );
}

#[test]
fn kernel_samples_timestamps_throttle_and_idle_cleanup() {
    // Software CPU clock, user IP/TID, registers and 4 KiB stack.
    let mut attr = [0u64; 12];
    attr[0] = 1 | (96 << 32);
    attr[2] = 10000000;
    attr[3] = 3 | (3 << 12);
    attr[5] = 96;
    let x86 = cfg!(target_arch = "x86_64");
    attr[10] = if x86 { (1 << 7) | (1 << 8) } else { 3 << 31 };
    attr[11] = 4096;
    let probe = unsafe { syscall(if x86 { 298 } else { 241 }, attr.as_ptr(), 0, -1, -1, 8) };
    if probe < 0 {
        eprintln!(
            "kernel sampling unavailable: {}",
            std::io::Error::last_os_error()
        );
        return;
    }
    drop(unsafe { OwnedFd::from_raw_fd(probe as i32) });
    for (workers, cpus) in [(0, 4), (0, 1), (68, 1)] {
        let _s = Session::new("");
        let child = target(workers, true);
        let (out, p) = counting(false);
        let fds: Vec<_> = (0..cpus)
            .map(|cpu| subscribe(&child, 200, p, cpu))
            .collect();
        let c = Collector::new();
        if workers == 0 && cpus == 1 {
            c.poll(false);
            pause_ms(150);
            let before = bpftime_rs_clock(1);
            c.poll(false);
            assert!(get(out, 0) >= 4);
            let (first, last) = (get(out, 2), get(out, 3));
            assert!(first > 0 && first < before && last >= first + 5_000_000);
            continue;
        }
        if workers == 0 {
            ticks(&c, 40, 10);
            assert_eq!(get(out, 1), (child.0 as u64) * 0x1_0000_0001);
        } else {
            ticks(&c, 47, 15);
        }
        assert!(get(out, 0) >= 5);
        let count = |idle| unsafe { bpftime_perf_event_count(c.sampler, idle) };
        assert!((1..30).contains(&count(false)));
        if workers > 0 {
            drop(child);
            pause_ms(520);
            c.poll(false);
            assert_eq!((count(false), count(true)), (0, 0));
        } else {
            for fd in fds {
                assert_eq!(unsafe { set_event_enabled(fd, false) }, 0);
            }
            ticks(&c, 1, 10);
            let frozen = get(out, 0);
            ticks(&c, 10, 10);
            assert_eq!(get(out, 0), frozen);
        }
    }
    env::set_var("BPFTIME_PERF_STACK_BYTES", "32768");
    env::set_var("BPFTIME_PERF_RING_PAGES", "64");
    let _s = Session::new("");
    let child = target(0, true);
    let (out, p) = counting(false);
    let fd = subscribe(&child, 200, p, 0);
    let c = Collector::new();
    ticks(&c, 40, 10);
    assert!(get(out, 0) >= 5);
    assert!((0..20).any(|_| {
        pause_ms(6);
        c.poll(false);
        let before = get(out, 0);
        pause_ms(2);
        c.poll(false);
        get(out, 0) > before
    }));
    assert_eq!(unsafe { set_event_enabled(fd, false) }, 0);
    env::remove_var("BPFTIME_PERF_STACK_BYTES");
    env::remove_var("BPFTIME_PERF_RING_PAGES");
}

#[test]
fn mmapable_array_uses_kernel_stride() {
    extern "C" {
        fn bpf_map_update_elem(fd: i32, k: &u32, v: &u32, flags: u64) -> i32;
        fn bpf_map_lookup_elem(fd: i32, k: &u32, v: &mut u32) -> i32;
    }
    let _session = Session::new("");
    unsafe {
        // The extensible options prefix ends with map_flags at offset 28.
        let opts = [32u64, 0, 0, (1 << 10) << 32]; // BPF_F_MMAPABLE
        let fd = bpf_map_create(
            2,
            c"stride_array".as_ptr(),
            4,
            4,
            8,
            (&raw const opts).cast_mut().cast(),
        );
        if fd < 0 && matches!(*__errno_location(), 1 | 13 | 19 | 38) {
            std::eprintln!("privileged BPF map creation unavailable");
            return;
        }
        assert!(fd >= 0);
        let _owner = OwnedFd::from_raw_fd(fd);
        // BPF_OBJ_GET_INFO_BY_FD has the same leading type/id words for maps.
        let mut info = [0u32; 64];
        assert_eq!(
            bpf_obj_get_info_by_fd(fd, info.as_mut_ptr().cast(), &mut 256),
            0
        );
        let attr = MapAttr {
            ty: 1002,
            key_size: 4,
            value_size: 4,
            max_ents: 8,
            kernel_bpf_map_id: info[1],
            ..Default::default()
        };
        let map = bpftime_maps_create(-1, c"stride".as_ptr(), attr);
        assert!(map >= 0);
        let mut got = 0;
        for k in 0..8 {
            let w = 0x9e3779b1u32.wrapping_mul(k + 1);
            assert_eq!(bpf_map_update_elem(fd, &k, &w, 0), 0);
            let ptr = bpftime_map_lookup_elem(map, (&raw const k).cast()).cast::<u32>();
            assert_eq!(ptr.as_ref(), Some(&w));
            let u = 0x85ebca77u32 ^ (k * 0x01010101);
            assert_eq!(
                bpftime_map_update_elem(map, (&raw const k).cast(), (&raw const u).cast(), 0),
                0
            );
            assert_eq!(bpf_map_lookup_elem(fd, &k, &mut got), 0);
            assert_eq!(got, u);
        }
        assert_eq!(
            bpftime_map_delete_elem(map, std::ptr::from_ref(&4).cast()),
            0
        );
        assert_eq!(bpf_map_lookup_elem(fd, &4, &mut got), 0);
        assert_eq!(got, 0);
        bpftime_close(map);
    }
}
