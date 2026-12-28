// SPDX-License-Identifier: MIT
use super::{open_event, page, PERF_SIZES, SP};
use crate::support::*;
use bpftime_runtime::linux::tid as gettid;
use bpftime_runtime::*;
use std::sync::{atomic::Ordering::Acquire, Barrier, Mutex, MutexGuard};
use std::{collections::BTreeSet, io::Error, time::Instant};

unsafe extern "C" {
    fn sched_getaffinity(pid: i32, n: usize, set: &mut [u64; 16]) -> i32;
    fn sched_setaffinity(pid: i32, n: usize, set: &[u64; 16]) -> i32;
}

// Hold this across environment changes and teardown of the process-wide SHM session.
pub(super) fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
// Tuple fields drop in order, so teardown finishes before the next test enters.
fn session() -> (Session, MutexGuard<'static, ()>) {
    let guard = serial();
    (Session::new(""), guard)
}

fn kernel_map_id(fd: &KernelMap) -> u32 {
    // BPF_OBJ_GET_INFO_BY_FD starts with the map type and ID.
    let mut info = [0u32; 64];
    let mut attr = [
        u64::from(fd.as_raw_fd() as u32) | (256u64 << 32),
        info.as_mut_ptr() as u64,
    ];
    let rc = unsafe { bpftime_runtime::sys!(SYS_BPF, 15, attr.as_mut_ptr(), 16) } as i32;
    assert_eq!(rc, 0);
    info[1]
}
fn event(cpu: i32) -> i32 {
    let fd = probe_event(-1, cpu, b"", 0, 1, 0);
    assert!(fd >= 0 && !bpftime_perf_data(fd).is_null());
    fd
}
fn buffer(fd: i32, len: usize, expected: i32) -> Ptr {
    let mapped = preserves_errno(|| unsafe { perf_mapping(bpftime_perf_data(fd), page() + len) });
    assert_eq!(mapped.err().unwrap_or(0), i64::from(expected));
    let p = mapped.unwrap_or(null_mut());
    assert_eq!(p.is_null(), expected != 0);
    p
}
fn perf(fd: i32) -> &'static PerfData {
    unsafe { &*bpftime_perf_data(fd) }
}
fn emit(fd: i32, data: &[u8]) -> i32 {
    unsafe { bpftime_perf_event_output(fd, data.as_ptr(), data.len()) }
}
fn write(fd: i32, a: u32, b: u32) -> i32 {
    emit(fd, [a, b].map(u32::to_ne_bytes).as_flattened())
}
// perf_event_mmap_page has data_head and data_tail at offsets 1024 and 1032.
fn head_tail(p: Ptr) -> [u64; 2] {
    unsafe { core::ptr::read(p.wrapping_add(1024).cast()) }
}
fn set_meta(p: Ptr, off: usize, value: u64) {
    unsafe { core::ptr::write(p.wrapping_add(1024 + off).cast(), value) };
}
fn word_at(p: Ptr, off: usize) -> u32 {
    unsafe { core::ptr::read(p.wrapping_add(page() + off).cast()) }
}
fn records(p: Ptr, size: usize) -> (Vec<(u32, u32)>, u64) {
    let [end, mut offset] = head_tail(p);
    let (mut samples, mut lost) = (vec![], 0);
    while offset < end {
        let start = offset as usize % size;
        let word = |i| word_at(p, (start + i) % size);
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
                assert_eq!(len, 24);
                assert_eq!(word(8), 12);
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
    let _session = session();
    let fd = event(0);
    let (p, start) = (buffer(fd, 1 << 20, 0), Barrier::new(4));
    let before = bpftime_shm_lock_trylock_skips();
    let accepted = Mutex::new(BTreeSet::new());
    let run = |i| {
        start.wait();
        for j in 0..256 {
            match write(fd, i as u32, j) {
                0 => _ = accepted.lock().unwrap().insert((i as u32, j)),
                -16 => {}
                rc => panic!("write: {rc}"),
            }
        }
    };
    with_workers(3, run, || run(3));
    let accepted = accepted.into_inner().unwrap();
    let lost_records = &perf(fd).lost_records;
    let pending = lost_records.load(Acquire);
    let (samples, lost) = records(p, 1 << 20);
    let busy = 1024 - accepted.len() as u64;
    assert!(bpftime_ready(fd) && !accepted.is_empty());
    assert_eq!(bpftime_shm_lock_trylock_skips() - before, busy);
    assert_eq!(lost + pending, busy);
    assert_eq!(samples.len(), accepted.len());
    assert_eq!(samples.into_iter().collect::<BTreeSet<_>>(), accepted);
    let (prev, data) = (head_tail(p)[0], [0u8; 65517]);
    assert_eq!(emit(fd, &data[..65516]), 0);
    assert!(bpftime_ready(fd));
    assert_eq!(head_tail(p)[0] - prev, 65528 + 32 * u64::from(pending > 0));
    assert_eq!(lost_records.load(Acquire), 0);
    assert_eq!(preserves_errno(|| emit(fd, &data)), -7);
}

#[test]
fn wrapped_and_shared_mappings() {
    let _session = session();
    let fd = event(0);
    assert_eq!(write(fd, 0, 0), 0);
    assert!(!bpftime_ready(fd));
    let p = buffer(fd, 64, 0);
    for i in 0..4 {
        assert_eq!(write(fd, 1, i), 0);
        assert!(bpftime_ready(fd));
        assert_eq!(records(p, 64), (vec![(1, i)], 0));
        set_meta(p, 8, head_tail(p)[0]);
    }
    let fd = event(0);
    let meta = perf(fd);
    assert_eq!(meta.mapping.len.load(Acquire), 0);
    let p = buffer(fd, 2 * page(), 0);
    assert_eq!(p as usize % page(), 0);
    let name = env::var("BPFTIME_GLOBAL_SHM_NAME").unwrap();
    let path = CString::new(format!("/dev/shm/{name}")).unwrap();
    let file = bpftime_runtime::linux::OwnedFd::open(&path, 2).unwrap();
    let offset = meta.mapping.offset.load(Acquire);
    let alias = unsafe {
        bpftime_runtime::linux::MappedRegion::try_map(0, 3 * page(), 3, 1, file.as_raw(), offset)
    }
    .unwrap();
    set_meta(p, 0, 99);
    assert_eq!(head_tail(alias.as_ptr())[0], 99);
    set_meta(alias.as_ptr(), 8, 77);
    assert_eq!(head_tail(p)[1], 77);
    unsafe { *p.add(page()) = 0x35 };
    drop(alias);
    buffer(fd, 4 * page(), -22);
    assert_eq!(buffer(fd, 2 * page(), 0), p);
    assert_eq!(meta.mapping.len.load(Acquire), 3 * page());
    assert_eq!(head_tail(p), [99, 77]);
    assert_eq!(word_at(p, 0) as u8, 0x35);
}

#[test]
fn exhausted_shared_memory() {
    let _guard = serial();
    env::set_var("BPFTIME_SHM_MEMORY_MB", "1");
    env::set_var("BPFTIME_MAX_FD_COUNT", "128");
    let _session = Session::new("");
    env::remove_var("BPFTIME_SHM_MEMORY_MB");
    env::remove_var("BPFTIME_MAX_FD_COUNT");
    buffer(event(0), 2 << 20, -12);
}

#[test]
fn fork_skips_contention_and_recovers_dead_writer() {
    let _session = session();
    let fd = event(0);
    let (p, perf) = (buffer(fd, 65536, 0), perf(fd));
    let acquire = || perf.write_lock.acquire().unwrap();
    let (guard, before) = (acquire(), bpftime_shm_lock_trylock_skips());
    assert_eq!(preserves_errno(|| write(fd, 0, 0)), -16);
    assert_eq!(bpftime_shm_lock_trylock_skips() - before, 1);
    assert_eq!(perf.lost_records.load(Acquire), 1);
    drop(guard);
    assert_eq!(write(fd, 1, 10), 0);
    assert_eq!(perf.lost_records.load(Acquire), 0);
    Child::start(|| assert_eq!(write(fd, 2, 20), 0)).finish();
    drop(Child::stopped(|| {
        let _guard = acquire();
        stop();
    }));
    assert_eq!(write(fd, 3, 30), 0);
    assert!(bpftime_ready(fd));
    assert_eq!(buffer(fd, 65536, 0), p);
    let [head, tail] = head_tail(p);
    assert_eq!(head - tail, 32 + 3 * 24);
    assert_eq!(word_at(p, tail as usize % 65536), 2);
    assert_eq!(records(p, 65536), (vec![(1, 10), (2, 20), (3, 30)], 1));
    let guard = acquire();
    assert!(bpftime_ready(fd));
    assert_eq!(perf.mapping.len.load(Acquire), page() + 65536);
    assert_eq!(buffer(fd, 65536, 0), p);
    buffer(fd, 131072, -22);
    drop(guard);
}

#[test]
fn helper_preserves_affinity_and_errno() {
    let _session = session();
    let data = [0u8; 65535];
    let output =
        |fd: i32, n| unsafe { bpf_perf_event_output(0, fd as u64, 0, data.as_ptr() as u64, n) };
    let affinity = |set: Option<&[u64; 16]>| {
        let mut mask = [0u64; 16];
        let rc = unsafe {
            set.map_or_else(
                || sched_getaffinity(0, 128, &mut mask),
                |m| sched_setaffinity(0, 128, m),
            )
        };
        assert_eq!(rc, 0);
        mask
    };
    let before = affinity(None);
    assert_eq!(output(-1, 4), u64::MAX);
    assert_eq!(affinity(None), before);
    let mut nonzero = before;
    nonzero[0] &= !1;
    if nonzero != [0; 16] {
        affinity(Some(&nonzero));
        let (rc, after) = (output(map(4, 1), 4), affinity(None));
        affinity(Some(&before));
        assert_eq!((rc, after), (u64::MAX, nonzero));
    }
    let (fd, pe) = (map(4, 1024), event(0));
    buffer(pe, page(), 0);
    let allowed = |&i: &usize| before[i / 64] & (1 << (i % 64)) != 0;
    for i in (0..1024).filter(allowed) {
        put(fd, i as i32, pe);
    }
    assert_eq!(output(fd, 65535), u64::MAX);
    let guard = perf(pe).write_lock.acquire().unwrap();
    assert_eq!(output(fd, 1), u64::MAX);
    drop(guard);
    assert_eq!(output(fd, 4), 0);
    assert_eq!(affinity(None), before);
    let kernel = kernel_map(4, c"perf", 1, 0);
    let shared = map_with_id(1004, 1, kernel.as_ref().map_or(0, kernel_map_id));
    let broken = map(1004, 1);
    for (fd, n, err) in [(-1, 16, -22), (shared, 449, -7), (broken, 16, -1)] {
        assert_eq!(
            preserves_errno(|| shared_perf_event_output(fd, &data[..n])),
            err
        );
    }
    assert_eq!(preserves_errno(|| output(shared, 449)), u64::MAX);
}

#[test]
fn sample_routes_task_stack_and_remote_memory_helpers() {
    let _session = session();
    let stack = 0x8877665544332211u64;
    let mut sample = PerfSample {
        pid: std::process::id() as i32,
        tid: gettid(),
        fsbase: 0x7f1234567800,
        stack_rsp: 0x7fff00001000,
        stack_data: (&raw const stack).cast(),
        stack_len: 8,
        ..Default::default()
    };
    with_sample(Some(&sample), || unsafe {
        let task = current_task() as usize;
        assert_ne!(task, 0);
        let fs = [btf::FSBASE, btf::TP_VALUE].map(|off| (task + off, sample.fsbase));
        for (src, val) in fs.into_iter().chain([(sample.stack_rsp, stack)]) {
            let mut out = 0u64;
            assert_eq!(probe((&raw mut out) as usize, 8, src), 0);
            assert_eq!(out, val);
        }
        let (mut text, target) = ([0u8; 32], c"hello_override_str");
        let dst = text.as_mut_ptr() as usize;
        let n = bpf_probe_read_str(dst, text.len(), target.as_ptr() as u64, 0, 0);
        assert_eq!(n, target.count_bytes() as i64 + 1);
        assert_eq!(CStr::from_bytes_until_nul(&text).unwrap(), target);
    });
    let (out, mut host) = (map(2, 3), 0x1122334455667788u64);
    let addr = (&raw mut host) as usize;
    let load = |r, v: usize| [ins(0x18, r, 0, 0, v as i32), v as u64 & !0xffff_ffff];
    let mut code = vec![ins(0x7a, 10, 0, -16, 0)];
    code.extend(load(1, addr));
    code.extend([copy(2, 10), add(2, -16), mov(3, 8), call(36), copy(6, 0)]);
    store(&mut code, out, 0, 6);
    let stack_word = ins(0x79, 6, 10, -16, 0);
    for (key, src, result) in [(1, addr, copy(6, 0)), (2, sample.stack_rsp, stack_word)] {
        code.extend([copy(1, 10), add(1, -16), mov(2, 8)]);
        code.extend(load(3, src));
        code.extend([call(113), result]);
        store(&mut code, out, key, 6);
    }
    sample.pid = i32::MAX;
    let (fd, c) = (returning_zero(c"safety", 7, code), Collector::default());
    with_sample(Some(&sample), || _ = c.run(fd, &mut ()));
    assert_eq!(host, 0x1122334455667788);
    assert_eq!(
        [0, 1, 2].map(|i| get(out, i) as i64),
        [-1, -14, stack as i64]
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn thread_bases_in_anonymous_and_named_mappings() {
    let _session = session();
    use std::os::unix::net::UnixDatagram;
    fn name_mapping(fs: usize) -> bool {
        let maps = std::fs::read("/proc/self/maps").unwrap();
        bpftime_runtime::maps::find(&maps, fs).is_some_and(|(v, _)| unsafe {
            let name = c"tls test".as_ptr();
            bpftime_runtime::sys!(SYS_PRCTL, 0x53564d41, 0, v.lo, v.hi - v.lo, name) == 0
        })
    }
    for (workers, named) in [(16, false), (4, true)] {
        let (rx, tx) = UnixDatagram::pair().unwrap();
        let child = Child::start(|| {
            let report = || {
                let fs: usize;
                unsafe { core::arch::asm!("mov {}, fs:[0]", out(reg) fs) };
                let ok = !named || name_mapping(fs);
                let pair = [gettid() as u64, if ok { fs as u64 } else { 0 }];
                tx.send(pair.map(u64::to_ne_bytes).as_flattened()).unwrap();
                thread::park();
            };
            with_workers(workers, |_| report(), report);
        });
        rx.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        // Resolve only after every worker has published its mapping. The
        // sampler caches the whole process scan on the first lookup.
        let mut threads = vec![[[0; 8]; 2]; workers + 1];
        for msg in &mut threads {
            assert_eq!(rx.recv(msg.as_flattened_mut()).unwrap(), 16);
        }
        let c = Collector::default();
        for msg in threads {
            let [tid, fs] = msg.map(u64::from_ne_bytes);
            return_if!(named && fs == 0, eprintln!("mapping names unavailable"));
            let base = c.0.with(|s| s.tls.resolve(child.0, tid as i32));
            assert_eq!(base, fs);
        }
    }
}

fn count_on(child: &Child, rate: u64, main: bool, cpus: i32) -> (i32, Vec<i32>) {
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
    let program = returning_zero(c"count", 7, code);
    let subscribe = |cpu| {
        let event = event(cpu);
        assert_eq!(configure_perf(event, rate, true, child.0, true), 0);
        assert!(bpftime_attach_perf_to_bpf(event, program) >= 0);
        event
    };
    (fd, (0..cpus).map(subscribe).collect())
}
fn disable(fd: i32) {
    assert_eq!(set_event_enabled(fd, false), 0);
}
fn ticks(c: &Collector, n: usize, ms: u64) {
    for _ in 0..n {
        c.poll(false);
        pause_ms(ms);
    }
}
fn target(workers: usize, busy: bool) -> Child {
    let child = Child::stopped(|| {
        let n = workers + usize::from(busy && workers > 0);
        let ready = Barrier::new(n + 1);
        let run = |i| {
            ready.wait();
            if i == n {
                stop();
            }
            return_if!(!busy || i < workers, thread::park());
            let (data, mut v) = (std::hint::black_box([1u64; 2048]), 0);
            loop {
                v = std::hint::black_box(v + data[v as usize % 2048]);
            }
        };
        with_workers(n, run, || run(n));
    });
    child.signal(18);
    pause_ms(80);
    child
}

#[test]
fn wall_clock_subscription_replacement_and_independent_rates() {
    let _session = session();
    let [a, b] = std::array::from_fn(|_| target(0, false));
    let subscribe = |child, rate| count_on(child, rate, false, 1);
    let ((old, events), c) = (subscribe(&a, 50), Collector::default());
    ticks(&c, 25, 10);
    assert!(get(old, 0) >= 5);
    disable(events[0]);
    ticks(&c, 1, 10);
    let (frozen, (replacement, events)) = (get(old, 0), subscribe(&a, 50));
    ticks(&c, 10, 10);
    assert!(get(old, 0) == frozen && get(replacement, 0) >= 1);
    disable(events[0]);
    let (rates, start) = ([subscribe(&a, 1).0, subscribe(&b, 20).0], Instant::now());
    ticks(&c, 120, 10);
    let [slow, fast] = rates.map(|fd| get(fd, 0));
    assert_eq!(get(old, 0), frozen);
    assert!((1..=start.elapsed().as_secs() + 2).contains(&slow) && fast >= 16 && fast >= 3 * slow);
}

#[test]
fn wall_clock_prioritizes_main_thread() {
    let _session = session();
    let child = target(511, false);
    let (out, _) = count_on(&child, 100, true, 1);
    ticks(&Collector::default(), 40, 15);
    let [total, main] = [0, 2].map(|k| get(out, k));
    let valid_total = main + 32..=main * 32;
    assert!(main >= 30 && valid_total.contains(&total), "{main}/{total}");
}

#[test]
fn kernel_samples_timestamps_throttle_and_idle_cleanup() {
    let _guard = serial();
    // Software CPU clock, user IP/TID, registers and 4 KiB stack.
    let probe = [0, 10_000_000, 3 | (3 << 12), 96, 3 << SP, 4096];
    if let Err(rc) = open_event(0, probe) {
        let error = Error::from_raw_os_error(-rc);
        return eprintln!("kernel sampling unavailable: {error}");
    }
    // Four full 32 KiB records exceed a 128 KiB ring. Keep the 8 KiB timestamp case.
    let (stack, pages) = PERF_SIZES;
    for (workers, cpus, bytes) in [(0, 4, 0), (0, 1, 8192), (68, 1, 0), (0, 1, 32768)] {
        let overrides = [(stack, bytes), (pages, if bytes == 32768 { 64 } else { 0 })];
        for (key, n) in overrides.into_iter().filter(|&(_, n)| n != 0) {
            env::set_var(key, n.to_string());
        }
        let _s = Session::new("");
        let child = target(workers, true);
        let (out, fds) = count_on(&child, 200, false, cpus);
        let c = Collector::default();
        if bytes == 8192 {
            ticks(&c, 1, 150);
            let before = clock(1);
            c.poll(false);
            assert!(get(out, 0) >= 4);
            let [first, last] = [2, 3].map(|k| get(out, k));
            assert!(first > 0 && first < before && last >= first + 5_000_000);
            env::remove_var(stack);
            continue;
        }
        let (n, delay) = if workers == 0 { (40, 10) } else { (47, 15) };
        ticks(&c, n, delay);
        assert!(get(out, 0) >= 5);
        if bytes == 32768 {
            let poll = |ms| {
                pause_ms(ms);
                c.poll(false);
                get(out, 0)
            };
            assert!((0..20).any(|_| poll(6) < poll(2)));
            disable(fds[0]);
            continue;
        }
        assert!((1..30).contains(&c.0.with(|s| s.entries.len())));
        if workers > 0 {
            drop(child);
            pause_ms(520);
            c.poll(false);
            let counts = c.0.with(|s| (s.entries.len(), s.activity.len()));
            assert_eq!(counts, (0, 0));
        } else {
            assert_eq!(get(out, 1), (child.0 as u64) * 0x1_0000_0001);
            fds.into_iter().for_each(disable);
            ticks(&c, 1, 10);
            let frozen = get(out, 0);
            ticks(&c, 10, 10);
            assert_eq!(get(out, 0), frozen);
        }
    }
    let _ = [stack, pages].map(|key| env::remove_var(key));
}

#[test]
fn mmapable_array_uses_kernel_stride() {
    let _session = session();
    let owner = kernel_map(2, c"stride_array", 8, 1 << 10); // BPF_F_MMAPABLE
    let err = owner.as_ref().err().and_then(Error::raw_os_error);
    let unavailable = matches!(err, Some(1 | 13 | 19 | 38));
    return_if!(unavailable, eprintln!("BPF map unavailable"));
    let owner = owner.unwrap();
    let fd = owner.as_raw_fd();
    let map = map_with_id(1002, 8, kernel_map_id(&owner));
    for k in 0..8 {
        let (w, u) = (
            0x9e3779b1u32.wrapping_mul(k + 1),
            0x85ebca77u32 ^ (k * 0x01010101),
        );
        unsafe {
            let mut attr = [
                u64::from(fd as u32),
                (&raw const k) as u64,
                (&raw const w) as u64,
                0,
            ];
            assert_eq!(bpftime_runtime::sys!(SYS_BPF, 2, attr.as_mut_ptr(), 32), 0);
            assert_eq!(element(map, k as i32).cast::<u32>().as_ref(), Some(&w));
        }
        put(map, k as i32, u as i32);
        assert_eq!(kernel_value(&owner, k), u);
    }
    delete(map, 4);
    assert_eq!(kernel_value(&owner, 4), 0);
    bpftime_close(map);
}
