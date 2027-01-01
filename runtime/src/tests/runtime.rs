// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
extern crate std;
use super::*;
pub(crate) use crate::sys::os::getpagesize;
use crate::{
    map::{dispatch, hash, perf},
    shm::{
        handler_manager,
        lock::{self, ShmLock},
    },
    sys::{self, EINVAL},
};
use core::sync::atomic::Ordering::Relaxed;
use core::sync::atomic::{AtomicU32, AtomicU64};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn exec_aot(prog: &ProgState, mem: &mut [u8], out: &mut u64) -> i32 {
    unsafe { rs_exec(prog, mem, out, false) }
}

// Use the current test name so the subprocess cannot silently select zero cases after a rename.
pub(crate) fn reexec() -> Option<std::process::Command> {
    use std::{env, process::Command, thread};
    let thread = thread::current();
    let case = thread.name().unwrap_or_else(|| panic!("unnamed case"));
    return_if!(env::var("BPFTIME_TEST_CHILD").as_deref() == Ok(case), None);
    let mut cmd = Command::new(env::current_exe().unwrap_or_else(|e| panic!("{e}")));
    cmd.args(["--exact", case, "--nocapture"])
        .env("BPFTIME_TEST_CHILD", case)
        .stdout(std::process::Stdio::null());
    Some(cmd)
}

pub(crate) fn with_segment(unlink: bool, run: impl FnOnce()) {
    if let Some(mut cmd) = reexec() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let name = std::format!(
            "bpftime-seg-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Relaxed)
        );
        let ok = cmd
            .env("BPFTIME_GLOBAL_SHM_NAME", &name)
            .env("BPFTIME_SHM_MEMORY_MB", "16")
            .status();
        let _ = std::fs::remove_file(std::format!("/dev/shm/{name}"));
        return assert!(
            ok.as_ref().is_ok_and(std::process::ExitStatus::success),
            "{ok:?}"
        );
    }
    unsafe {
        bpftime_initialize_global_shm(0);
        assert!(bpftime_global_shm_is_initialized());
        // Unlink private mappings immediately. Children inherit them until process exit.
        if unlink {
            bpftime_remove_global_shm();
        }
        run();
        bpftime_destroy_global_shm();
    }
}

extern "C" {
    pub(crate) fn fork() -> i32;
    pub(crate) fn kill(pid: i32, sig: i32) -> i32;
    pub(crate) fn prctl(op: i32, ...) -> i32;
    pub(crate) fn signal(sig: i32, handler: usize) -> usize;
    pub(crate) fn raise(sig: i32) -> i32;
    pub(crate) fn _exit(status: i32) -> !;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    pub(crate) fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    pub(crate) fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    pub(crate) fn munmap(addr: *mut u8, len: usize) -> i32;
}

// Guard both ends so a partial copy reaches an inaccessible page.
pub(crate) unsafe fn pages(count: usize, body: impl FnOnce(usize, usize)) {
    let n = getpagesize() as usize;
    const ANON: i32 = crate::sys::abi::MAP_ANONYMOUS;
    let p = unsafe { mmap(core::ptr::null_mut(), (count + 2) * n, 0, ANON | 2, -1, 0) };
    assert_ne!(p as isize, -1);
    assert_eq!(unsafe { mprotect(p.add(n), count * n, 3) }, 0);
    body(unsafe { p.add(n) } as usize, n);
    assert_eq!(unsafe { munmap(p, (count + 2) * n) }, 0);
}

pub(crate) unsafe fn fork_run(body: impl FnOnce() -> bool) -> i32 {
    let pid = unsafe { fork() };
    assert!(pid >= 0);
    if pid == 0 {
        unsafe { _exit(i32::from(!body())) }
    }
    pid
}

pub(crate) fn wait(pid: i32) -> i32 {
    let mut status = 0;
    assert!(pid > 0);
    loop {
        let rc = unsafe { waitpid(pid, &mut status, 0) };
        if rc >= 0 {
            assert_eq!(rc, pid);
            return status;
        }
        assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(4));
    }
}

pub(crate) unsafe fn preserves_errno<T>(value: i32, f: impl FnOnce() -> T) -> T {
    let p = sys::errno_slot();
    p.set(value);
    let result = f();
    assert_eq!(p.get(), value);
    result
}

pub(crate) fn with_lock(run: impl FnOnce(&ShmLock)) {
    let lock = ShmLock::default();
    assert!(unsafe { lock.init() });
    run(&lock);
    unsafe { lock.destroy() }
}

pub(crate) fn parallel(n: u32, work: impl Fn(u32) + Sync) {
    workers(n, work, || {});
}

pub(crate) fn workers<T>(n: u32, work: impl Fn(u32) + Sync, main: impl FnOnce() -> T) -> T {
    let ready = std::sync::Barrier::new(n as usize + 1);
    std::thread::scope(|scope| {
        let run = |i| {
            ready.wait();
            work(i);
        };
        for i in 0..n {
            scope.spawn(move || run(i));
        }
        ready.wait();
        main()
    })
}

pub(crate) fn attr(ty: i32, key_size: u32, value_size: u32, max_ents: u32) -> MapAttr {
    MapAttr {
        ty,
        key_size,
        value_size,
        max_ents,
        flags: (ty == dispatch::LPM_TRIE) as u64,
        ..MapAttr::default()
    }
}
#[test]
fn log_levels() {
    for (spec, expected) in [
        (" trace ", 0),
        ("Debug", 1),
        ("info", 2),
        ("warn", 3),
        (" WARNING ", 3),
        ("err", 4),
        ("error", 4),
        ("Critical", 5),
        ("OFF", 6),
        ("stderr=debug", 1),
        ("info, stderr=ERROR", 4),
        (" STDERR = err , debug", 4),
        ("other=off, warn", 3),
        ("stderr=unknown", 2),
    ] {
        assert_eq!(
            logger::level::<false>(spec.as_bytes(), true),
            expected,
            "{spec}"
        );
    }
    assert_eq!(
        logger::level::<false>(b"stderr=off,bpftime_logger=trace", false),
        0
    );
}

#[test]
fn log_level_precedence() {
    let Some(mut cmd) = reexec() else {
        let expected = std::env::var("BPFTIME_TEST_LOG_LEVEL").unwrap_or_default();
        assert_eq!(Ok(log_level(true)), expected.parse());
        return;
    };
    // Isolate the environment from parallel tests.
    let spd = "SPDLOG_LEVEL";
    let fallback = "BPFTIME_LOG_LEVEL";
    for (vars, expected) in [
        (&[(fallback, "OFF")][..], "6"),
        (&[(spd, "trace")], "0"),
        (&[(spd, "warn"), (fallback, "INFO")], "3"),
        (&[(spd, ""), (fallback, "DEBUG")], "1"),
    ] {
        cmd.env_remove(spd).env_remove(fallback);
        cmd.envs(vars.iter().copied())
            .env("BPFTIME_TEST_LOG_LEVEL", expected);
        assert!(cmd.status().is_ok_and(|s| s.success()), "{vars:?}");
    }
}

#[test]
fn bounded_reentry_and_slot_exhaustion() {
    // Other contended locks also increment the process-wide skip count.
    if let Some(mut cmd) = reexec() {
        assert!(cmd.status().is_ok_and(|s| s.success()));
        return;
    }
    let slots = [ShmLock::default(), ShmLock::default()];
    // Stable storage until the last lease is returned.
    for m in &slots {
        assert!(!m.ready());
        assert!(unsafe { m.init() });
    }
    let before = bpftime_shm_lock_trylock_skips();
    let guard = slots[1].acquire_with_retries(0);
    assert!(guard.is_ok());
    assert!(unsafe { slots[1].init() });
    assert_eq!(slots[1].with_lock(false, || 7), 7);
    assert_eq!(slots[1].with_lock(true, || 7), -crate::sys::EBUSY);
    assert_eq!(lock::try_lease_slot(&slots, 3), 0);
    assert_eq!(lock::try_lease_slot(&slots, 1), -1);
    assert_eq!(bpftime_shm_lock_trylock_skips() - before, 2);
    drop(guard);
    assert_eq!(lock::try_lease_slot(&slots, 3), 1);
    for m in &slots {
        unsafe { m.release() };
        assert!(m.acquire_with_retries(1).is_ok());
        unsafe { m.destroy() };
        assert!(!m.ready());
    }
}
pub(crate) fn retry_busy(mut op: impl FnMut() -> i64) {
    use std::time::{Duration, Instant};

    let mut rc = op();
    // A preempted lock holder can outlast a fixed number of yields.
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut yields = 0;
    while rc == -crate::sys::EBUSY && Instant::now() < deadline {
        if yields < 64 {
            std::thread::yield_now();
            yields += 1;
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
        rc = op();
    }
    assert_eq!(rc, 0);
}
// Bounded private futex wait returns immediately when the word no longer matches `busy`.
#[test]
fn wait_while_returns_on_mismatch() {
    assert_eq!(wait_while(&AtomicU32::new(7), 9), 7);
}
#[test]
fn bounded_lock_rw_and_foreign_pid_fail_closed() {
    let mut lock = BoundedLock::new(1u32);
    *lock.get_mut() = 2;
    std::thread::scope(|scope| {
        let writer = lock
            .try_read(|first| {
                assert_eq!(lock.try_read(|second| (*first, *second)), Some((2, 2)));
                let handle = scope.spawn(|| lock.try_lock(|val| *val = 9));
                std::thread::sleep(std::time::Duration::from_millis(5));
                handle
            })
            .expect("read");
        assert_eq!(writer.join().expect("join"), Some(()));
    });
    assert_eq!(lock.try_read(|val| *val), Some(9));
    // A foreign-PID writer tag (inherited across fork) fails closed immediately without waiting.
    let foreign = (1u32 << 31) | ((sys::os::local_pid() as u32 ^ 1) & ((1 << 30) - 1)).max(1);
    lock.0.store(foreign, Release);
    assert!(lock.try_lock(|_| ()).is_none() && lock.try_read(|_| ()).is_none());
}
fixture!(with_lock, serialized_updates, |lock| {
    let count = AtomicU32::new(0);
    parallel(4, |_| {
        let increment = || {
            count.store(count.load(Relaxed) + 1, Relaxed);
            0
        };
        for _ in 0..1000 {
            retry_busy(|| lock.with_lock(true, increment));
        }
    });
    assert_eq!(count.load(Relaxed), 4000);
});

fixture!(with_lock, bounded_retries_and_reacquire, |lock| {
    use std::{sync::mpsc, time::Duration};
    let (tx, rx) = mpsc::channel();
    std::thread::scope(|scope| {
        let held = lock.acquire();
        assert!(held.is_ok());
        scope.spawn(|| {
            let before = bpftime_shm_lock_trylock_skips();
            let busy = Some(-crate::sys::EBUSY as i32);
            assert_eq!(lock.acquire().err(), busy);
            assert_eq!(lock.acquire_with_retries(0).err(), busy);
            assert_eq!(lock.acquire_with_retries(u32::MAX).err(), busy);
            let _ = tx.send(bpftime_shm_lock_trylock_skips() - before);
        });
        let skips = rx.recv_timeout(Duration::from_millis(100));
        drop(held);
        assert!(matches!(skips, Ok(3..)));
    });
    assert!(lock.acquire().is_ok());
    assert!(lock.acquire_with_retries(1).is_ok());
});

#[test]
fn perf_event_admission() {
    let enabled = core::sync::atomic::AtomicBool::new(false);
    assert_eq!(perf_set_enabled(None, true), -sys::EINVAL as i32);
    for value in [true, false] {
        assert_eq!(perf_set_enabled(Some(&enabled), value), 0);
        assert_eq!(enabled.load(Relaxed), value);
    }
    assert_eq!(
        shm::perf::admit(usize::MAX, None::<()>),
        Err(-sys::E2BIG as i32)
    );
}
#[test]
fn split_sample_preserves_slack_and_wraps_the_raw_size() {
    let data = [const { core::sync::atomic::AtomicU8::new(0) }; 32];
    let (head, tail) = (AtomicU64::new(24), AtomicU64::new(24));
    let buf = [1, 2, 3, 4];
    let ring = PerfRing {
        head: &head,
        tail: &tail,
        base: sys::ShmSlice(&data),
        capacity: 32,
    };
    let append = || ring.append(perf::sample_bytes, &buf);
    assert_eq!(append(), 0);
    assert_eq!(append(), -sys::ENOSPC as i32);
    assert_eq!(head.load(Relaxed), 40);
    let snapshot: [u8; 32] = core::array::from_fn(|idx| data[idx].load(Relaxed));
    assert_eq!(snapshot[24..28], perf::PERF_RECORD_SAMPLE.to_ne_bytes());
    assert_eq!(snapshot[..4], 4u32.to_ne_bytes());
    assert_eq!(snapshot[4..8], buf);

    // A full ring keeps both the pending loss and the new drop.
    let lost = AtomicU64::new(1);
    let rc = ring.output(&lost, &buf);
    assert_eq!((rc, lost.into_inner(), head.load(Relaxed)), (0, 2, 40));
}

#[test]
fn missing_storage_fails_before_access() {
    unsafe {
        assert!(!update_pid(&[], 1, true));
        assert_eq!(handler_manager::next_live(&[], 0), -1);
        assert!(
            sys::View::<hash::Map>::from_region(core::ptr::NonNull::dangling(), 0, 0).is_none()
        );
        let empty = Slab::default();
        let empty = sys::View::<Slab>::from_region(
            core::ptr::NonNull::from(&empty).cast(),
            size_of::<Slab>(),
            0,
        )
        .unwrap_or_else(|| unreachable!());
        let rc = empty.queue(Some(sys::Input::Local(&[1])), None, 5, 0, false);
        assert_eq!(rc, Err(-sys::EINVAL));
        assert!(map::with_slab(-1, |_| ()).is_none());
        let err = if option_env!("BPFTIME_CHECK_READ") == Some("0") {
            sys::EINVAL
        } else {
            sys::EFAULT
        };
        assert_eq!(bpf_probe_read_str(0, 1, c"".as_ptr() as u64, 0, 0), -err);
    }
}

#[test]
fn attach_scan_skips_reserved_slots() {
    use handler_manager::*;
    let slots = &[0, 0, 2, 2].map(AtomicU64::new);
    let ticket = prepare(&slots[1], false);
    assert!(finish(&slots[1], ticket, true) && installed(&slots[1]));
    for (start, expected) in [(usize::MAX, -1), (0, 2), (3, 3), (4, -1)] {
        assert_eq!(next_live(slots, start), expected);
    }
    assert!(publish(&slots[1], ticket));
    assert_eq!(next_live(slots, 0), 1);
}

#[test]
fn reset_invalidates_unpublished_ticket() {
    use handler_manager::*;
    let slots = &[const { AtomicU64::new(0) }; 128];
    let reserve = || {
        let t = prepare(&slots[3], false);
        assert_ne!(t, 0);
        assert!(finish(&slots[3], t, true) && installed(&slots[3]));
        t
    };
    let old = reserve();
    assert!(!is_free(&slots[3]));
    assert_eq!(live(slots, 3), 0);
    assert!(claim_reset(&slots[3]));
    clear(&slots[3]);
    assert!(is_free(&slots[3]));
    let next = reserve();
    assert!(!publish(&slots[3], old));
    assert!(publish(&slots[3], next));
    assert!(claim_reset(&slots[3]));
    clear(&slots[3]);
}

#[test]
fn array_key_and_cpu_bounds_preserve_errno() {
    let data = &mut [0u64; 4];
    let d = unsafe { sys::ShmSlice::new(data.as_mut_ptr().cast(), 32) };
    let val = Some(sys::Input::Local(&99u64.to_ne_bytes()));
    let mut err = 123;
    let mut p = MapPlan {
        ty: dispatch::ARRAY_OF_MAPS,
        size: 4,
        entries: 2,
        ..Default::default()
    };
    let before = host_errno();
    assert!(p.lookup(d, None, 2, 0, &mut err).is_null());
    assert_eq!(err, 123);
    for kind in [dispatch::PROG_ARRAY, dispatch::ARRAY_OF_MAPS] {
        p.ty = kind;
        for cpu in [-1, 0] {
            let empty = Default::default();
            assert!(p.lookup(empty, None, 0, cpu, &mut err).is_null());
        }
    }
    p.ty = dispatch::PERCPU_ARRAY;
    p.size = 8;
    p.entries = 4;
    err = 123;
    assert!(p.lookup(d, None, 0, -1, &mut err).is_null());
    assert_eq!(err, 123);
    assert!(p.lookup(d, None, 0, 0, &mut err).is_null());
    assert_eq!(err, -EINVAL as i32);
    assert_eq!(p.update(d, Some(0), val, 0, false), -EINVAL);
    p.ncpu = 1;
    p.slots = 1;
    assert_eq!(p.update(d, None, val, 0, false), -sys::ENOENT);
    assert_eq!(p.update(d, None, val, 3, false), -EINVAL);
    assert_eq!(host_errno(), before);
}

pub(crate) fn parallel_rounds(n: u32, rounds: u32, work: impl Fn(u32, u32) + Sync) {
    parallel(n, |worker| {
        for i in 0..rounds {
            work(worker, i);
        }
    });
}

fn isolated_segment(run: impl FnOnce()) {
    // Isolate process-wide global SHM from concurrent tests under parallel cargo test.
    if let Some(mut cmd) = reexec() {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let (pid, seq) = (std::process::id(), NEXT.fetch_add(1, Relaxed));
        let name = std::format!("bpf-rt-{pid}-{seq}");
        let ok = cmd
            .env("BPFTIME_GLOBAL_SHM_NAME", name)
            .status()
            .is_ok_and(|s| s.success());
        assert!(ok);
        return;
    }
    with_segment(true, run);
}

fn insn(op: u8, dst: u8, src: u8, off: i16, imm: i32) -> u64 {
    u64::from(op)
        | (u64::from(dst) << 8)
        | (u64::from(src) << 12)
        | (u64::from(off as u16) << 16)
        | (u64::from(imm as u32) << 32)
}

fn prog_array(id: i32, name: &core::ffi::CStr) -> i32 {
    let attr = MapAttr {
        ty: PROG_ARRAY,
        key_size: 4,
        value_size: 4,
        max_ents: 4,
        ..Default::default()
    };
    let pa = unsafe { bpftime_maps_create(id, name.as_ptr(), attr) };
    assert!(pa >= 0, "maps_create: {pa}");
    pa
}

unsafe fn load_tail_prog(
    name: &core::ffi::CStr,
    code: &[u64],
    fd: i32,
    jit: bool,
) -> StandaloneProg {
    let bytes: std::vec::Vec<u8> = code.iter().flat_map(|word| word.to_ne_bytes()).collect();
    let mut prog = StandaloneProg::alloc(fd, name.to_bytes(), sys::Input::Local(&bytes), 0)
        .unwrap_or_else(|err| panic!("alloc prog: {err}"));
    let state = prog.state_mut();
    state.ticket = fd_ticket(fd);
    state.register_groups([true, true, false]);
    assert_eq!(load_prog(Ok(state), jit), 0);
    prog
}

#[test]
fn iterative_128_hop_tail_call_fits_small_stack() {
    let modes: &[bool] = if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
        &[false, true]
    } else {
        &[false]
    };
    isolated_segment(|| {
        for (idx, &jit) in modes.iter().enumerate() {
            unsafe { (*config_ptr()).jit_enabled = jit };
            let (pa_id, prog_id) = (100 + idx as i32 * 2, 101 + idx as i32 * 2);
            let pa = prog_array(pa_id, c"pa");
            // Decrement remaining hops (ctx[0]), increment completed (ctx[1]), tail-call self.
            let code = [
                insn(0x79, 6, 1, 0, 0),
                insn(0x15, 6, 0, 10, 0),
                insn(0x07, 6, 0, 0, -1),
                insn(0x7b, 1, 6, 0, 0),
                insn(0x79, 7, 1, 8, 0),
                insn(0x07, 7, 0, 0, 1),
                insn(0x7b, 1, 7, 8, 0),
                insn(0xb7, 2, 0, 0, pa),
                insn(0xb7, 3, 0, 0, 0),
                insn(0x85, 0, 0, 0, 12),
                insn(0xb7, 0, 0, 0, -1),
                insn(0x95, 0, 0, 0, 0),
                insn(0x79, 0, 1, 8, 0),
                insn(0x95, 0, 0, 0, 0),
            ];
            let fd = unsafe {
                bpftime_progs_create(
                    prog_id,
                    code.as_ptr().cast(),
                    code.len(),
                    c"chain".as_ptr(),
                    7,
                )
            };
            assert!(fd >= 0, "progs_create: {fd}");
            let (mut key, mut val) = (0i32, fd);
            let rc = unsafe {
                apply(
                    pa,
                    1,
                    (&raw mut key).cast(),
                    (&raw mut val).cast(),
                    0,
                    false,
                )
            };
            assert_eq!(rc, 0, "apply update failed: {rc}");
            let prog = unsafe { load_tail_prog(c"chain", &code, fd, jit) };
            let prog_addr = prog.0.addr().get();
            let handle = std::thread::Builder::new()
                .stack_size(128 * 1024)
                .spawn(move || {
                    let prog_ref = unsafe { &*(prog_addr as *const ProgState) };
                    with_tail_cache(|| {
                        for (hops, expected) in [(32u64, 32u64), (128, 128), (129, u64::MAX)] {
                            let mut ctx = [hops, 0, 0, 0, 0, 0, 0, 0, 0, 0];
                            let bytes = unsafe {
                                core::slice::from_raw_parts_mut(
                                    ctx.as_mut_ptr().cast(),
                                    size_of_val(&ctx),
                                )
                            };
                            let mut out = 0u64;
                            let rc = unsafe { rs_exec(prog_ref, bytes, &mut out, false) };
                            assert_eq!(
                                (rc, out, ctx[1]),
                                (0, expected, hops),
                                "jit={jit} hops={hops}"
                            );
                        }
                    });
                })
                .unwrap_or_else(|err| panic!("thread failed: {err:?}"));
            handle
                .join()
                .unwrap_or_else(|err| panic!("thread failed: {err:?}"));
            drop(prog);
            bpftime_close(fd);
            bpftime_close(pa);
        }
    });
}

#[test]
fn tail_call_error_logs_failing_target_and_keeps_preexec_fallback() {
    isolated_segment(|| {
        unsafe { (*config_ptr()).jit_enabled = false };
        let pa = prog_array(120, c"pa_err");
        // Caller tries slot 0 (empty first, then OOB target); falls back to r0 = 42.
        let caller_code = [
            insn(0xb7, 2, 0, 0, pa),
            insn(0xb7, 3, 0, 0, 0),
            insn(0x85, 0, 0, 0, 12),
            insn(0xb7, 0, 0, 0, 42),
            insn(0x95, 0, 0, 0, 0),
        ];
        // Target reads past the 64-byte context in interpreter mode.
        let bad_code = [
            insn(0xb7, 1, 0, 0, 0),
            insn(0x79, 0, 1, 0, 0),
            insn(0x95, 0, 0, 0, 0),
        ];
        let cfd = unsafe {
            bpftime_progs_create(
                121,
                caller_code.as_ptr().cast(),
                caller_code.len(),
                c"caller".as_ptr(),
                7,
            )
        };
        let bfd = unsafe {
            bpftime_progs_create(
                122,
                bad_code.as_ptr().cast(),
                bad_code.len(),
                c"bad_target".as_ptr(),
                7,
            )
        };
        assert!(cfd >= 0 && bfd >= 0);
        let caller = unsafe { load_tail_prog(c"caller", &caller_code, cfd, false) };
        let caller_ref = unsafe { caller.0.as_ref() };
        let mut ctx = [0u8; 80];
        let mut out = 0u64;
        // Pre-execution failure (empty PROG_ARRAY slot) resumes caller with r0 = 42.
        let rc = unsafe { rs_exec(caller_ref, &mut ctx, &mut out, false) };
        assert_eq!((rc, out), (0, 42));
        // Point slot 0 at bad_target; runtime fault logs against bad_target, not caller.
        let (mut key, mut val) = (0i32, bfd);
        assert_eq!(
            unsafe {
                apply(
                    pa,
                    1,
                    (&raw mut key).cast(),
                    (&raw mut val).cast(),
                    0,
                    false,
                )
            },
            0
        );
        let attach_ctx = create_context();
        assert_eq!(ctx_run(attach_ctx, 2, -1), 0);
        let rc = unsafe { rs_exec(caller_ref, &mut ctx, &mut out, false) };
        assert!(rc < 0, "expected runtime fault from target, got rc={rc}");
        assert_eq!(caller_ref.exec_error_logged.load(Relaxed), 0);
        assert_eq!(
            with_program(attach_ctx, bfd, |bad| bad.exec_error_logged.load(Relaxed)),
            Some(1)
        );
        let mut logs = [LogRecord::EMPTY; 16];
        let count = drain_logs(&mut logs);
        assert!(
            logs[..count]
                .iter()
                .any(|rec| rec.level == 4
                    && rec.data[..rec.len as usize].starts_with(b"uBPF error:")),
            "expected uBPF runtime diagnostic to be routed into LogRing"
        );
        assert_eq!(close_context(attach_ctx), 0);
        drop(caller);
        bpftime_close(bfd);
        bpftime_close(cfd);
        bpftime_close(pa);
    });
}

#[cfg(all(target_os = "linux", feature = "llvm-aot"))]
#[ignore]
#[test]
fn aot_host() {
    fn permissions(addr: usize, expected: Option<&str>) {
        let text = std::fs::read_to_string("/proc/self/maps").expect("utf8");
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let (Some(range), Some(mode)) = (parts.next(), parts.next()) else {
                continue;
            };
            let Some((lo_hex, hi_hex)) = range.split_once('-') else {
                continue;
            };
            let (Ok(lo), Ok(hi)) = (
                usize::from_str_radix(lo_hex, 16),
                usize::from_str_radix(hi_hex, 16),
            ) else {
                continue;
            };
            if lo <= addr && addr < hi {
                assert_eq!(expected, Some(mode));
                return;
            }
        }
        assert_eq!(expected, None);
    }

    let fd: i32 = std::env::var("BPFTIME_AOT_FD")
        .expect("BPFTIME_AOT_FD must be set")
        .parse()
        .expect("valid fd");
    unsafe { initialize_global_shm(1, false) }.expect("open global shm");

    // Device program check: block index helper 503 has no host implementation.
    let dev_code: std::vec::Vec<u8> = [(503u64 << 32) | 0x85, 0x95]
        .iter()
        .flat_map(|word| word.to_ne_bytes())
        .collect();
    let mut dev_owned =
        StandaloneProg::alloc(-1, b"cuda__probe", sys::Input::Local(&dev_code), 4).expect("ok");
    let dev = dev_owned.state_mut();
    assert_eq!(load_program(dev), 0);
    assert!(dev.loaded && dev.native.load(core::sync::atomic::Ordering::Acquire) == 0 && !dev.aot);
    let ptr = dev.data.expect("data").as_ptr();
    let first_word = unsafe { ptr.cast::<u64>().read_unaligned() };
    assert_eq!(first_word >> 32, 503);
    assert_eq!(load_prog(Err(dev), false), -sys::ENOTSUP as i32);
    let mut result = 0u64;
    assert_eq!(
        unsafe { rs_exec(dev, &mut [], &mut result, false) },
        INVALID
    );
    drop(dev_owned);

    // A name alone must not bypass host helper resolution.
    let mut host_owned =
        StandaloneProg::alloc(-1, b"cuda__probe", sys::Input::Local(&dev_code), 0).expect("ok");
    let host = host_owned.state_mut();
    assert_eq!(load_program(host), INVALID);
    drop(host_owned);

    // Inspect the AOT ELF published by syscall-server for `fd`.
    let hdr_cell = shm::segment::mapped().expect("shm").slot(fd).expect("shm");
    let hdr = unsafe { &mut *hdr_cell.get() };
    let elf_ptr = object_slice(hdr).expect("aot object").ptr();
    assert!(hdr.aot_len > 64 && !elf_ptr.is_null());
    assert_eq!(
        unsafe { core::slice::from_raw_parts(elf_ptr, 4) },
        b"\x7fELF"
    );
    permissions(elf_ptr as usize, Some("rw-s"));
    assert_eq!(hdr.len, 16);
    let insns = hdr.insns().expect("ok");

    let mut prog_owned =
        StandaloneProg::alloc(fd, b"test", sys::Input::Shared(insns), 0).expect("ok");
    let prog = prog_owned.state_mut();
    assert_eq!(load_program(prog), 0);
    assert!(prog.aot);
    let entry = prog.native.load(core::sync::atomic::Ordering::Acquire);
    assert_ne!(entry, 0);
    // The PID helper is not approved for signal callbacks.
    assert!(load_prog(Err(prog), false) < 0);
    assert!(!prog
        .signal_ready
        .load(core::sync::atomic::Ordering::Acquire));
    permissions(entry, Some("r-xp"));

    let saved_len = hdr.aot_len;
    unsafe { elf_ptr.write(0) };
    assert_eq!(unsafe { rs_exec(prog, &mut [], &mut result, false) }, 0);
    assert_eq!(result >> 32, std::process::id() as u64);
    assert!(load_program(prog) < 0);
    assert_eq!(prog.native.load(core::sync::atomic::Ordering::Acquire), 0);
    permissions(entry, None);

    unsafe { elf_ptr.write(0x7f) };
    hdr.aot_len = u64::MAX;
    assert!(load_program(prog) < 0);
    assert_eq!(prog.native.load(core::sync::atomic::Ordering::Acquire), 0);
    hdr.aot_len = saved_len - 1;
    assert!(load_program(prog) < 0);
    assert_eq!(prog.native.load(core::sync::atomic::Ordering::Acquire), 0);
    hdr.aot_len = saved_len;
    drop(prog_owned);
    unsafe { detach_global_shm() };
}
