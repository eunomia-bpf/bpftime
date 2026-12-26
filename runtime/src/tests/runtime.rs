// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
extern crate std;
use super::*;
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
    #[cfg(not(target_os = "linux"))]
    pub(crate) fn getpagesize() -> i32;
    pub(crate) fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    pub(crate) fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    pub(crate) fn munmap(addr: *mut u8, len: usize) -> i32;
}

// Guard both ends so a partial copy reaches an inaccessible page.
pub(crate) unsafe fn pages(count: usize, body: impl FnOnce(usize, usize)) {
    let n = unsafe { getpagesize() } as usize;
    const ANON: i32 = if cfg!(target_os = "linux") {
        0x20
    } else {
        0x1000
    };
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
    let p = sys::raw::errno_slot().as_ptr().cast_const().cast_mut();
    unsafe { *p = value };
    let result = f();
    assert_eq!(unsafe { *p }, value);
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
// The child inherits the parent's contended word, but none of its waiters.
#[test]
fn inherited_owner_is_replaced_once() {
    let word = AtomicU32::new(17 | (1 << 31));
    let count = AtomicU32::new(0);
    parallel(4, |_| {
        let _guard = lock(&word, 23);
        let before = count.load(Relaxed);
        std::thread::yield_now();
        count.store(before + 1, Relaxed);
    });
    assert_eq!(count.load(Relaxed), 4);
    assert_eq!(word.load(Relaxed), 0);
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
            assert_eq!(lock.acquire_with_retries(u8::MAX).err(), busy);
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
    let mut data = [0u8; 32];
    let (head, tail) = (AtomicU64::new(24), AtomicU64::new(24));
    let buf = [1, 2, 3, 4];
    let base = data.as_mut_ptr();
    let ring = PerfRing {
        head: &head,
        tail: &tail,
        base,
        capacity: 32,
    };
    let append = || unsafe { ring.append(perf::sample, buf.as_ptr(), 4) };
    assert_eq!(append(), 0);
    assert_eq!(append(), -sys::ENOSPC as i32);
    assert_eq!(head.load(Relaxed), 40);
    assert_eq!(data[24..28], perf::PERF_RECORD_SAMPLE.to_ne_bytes());
    assert_eq!(data[..4], 4u32.to_ne_bytes());
    assert_eq!(data[4..8], buf);

    // A full ring keeps both the pending loss and the new drop.
    let lost = AtomicU64::new(1);
    let rc = unsafe { ring.output(&lost, buf.as_ptr(), 4) };
    assert_eq!((rc, lost.into_inner(), head.load(Relaxed)), (0, 2, 40));
}

#[test]
fn missing_storage_fails_before_access() {
    use core::ptr::{null, null_mut};
    unsafe {
        assert_eq!(bpftime_rs_prog_unload(null_mut(), false), INVALID);
        assert_eq!(bpftime_rs_load(null_mut(), false, null()), INVALID);
        assert!(!update_pid(&[], 1, true));
        assert_eq!(handler_manager::next_live(&[], 0), -1);
        assert!(hash::lookup(
            sys::View::from_region(null_mut(), 0, 0),
            &1,
            null_mut(),
            false
        )
        .is_null());
        let empty = Slab::default();
        let empty = sys::View::<Slab>::from_region(
            (&raw const empty).cast_mut().cast(),
            size_of::<Slab>(),
            0,
        )
        .unwrap_or_else(|| unreachable!());
        let rc = empty.queue(&mut 1u8, 5, 0);
        assert_eq!(rc, Err(-sys::EINVAL));
        assert!(stack_map(-1).is_none());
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
    let v = (&99u64 as *const u64).cast();
    let key = |k: &u32| core::ptr::from_ref(k).cast();
    let mut err = 123;
    let mut p = MapPlan {
        ty: dispatch::ARRAY_OF_MAPS,
        size: 4,
        entries: 2,
        ..Default::default()
    };
    unsafe {
        let before = host_errno();
        assert!(p.array_lookup(d, key(&2), 0, &mut err).is_null());
        assert_eq!(err, 123);
        for kind in [dispatch::PROG_ARRAY, dispatch::ARRAY_OF_MAPS] {
            p.ty = kind;
            for cpu in [-1, 0] {
                let empty = Default::default();
                assert!(p.array_lookup(empty, key(&0), cpu, &mut err).is_null());
            }
        }
        p.ty = dispatch::PERCPU_ARRAY;
        p.size = 8;
        p.entries = 4;
        err = 123;
        assert!(p.array_lookup(d, key(&0), -1, &mut err).is_null());
        assert_eq!(err, 123);
        assert!(p.array_lookup(d, key(&0), 0, &mut err).is_null());
        assert_eq!(err, -EINVAL as i32);
        assert_eq!(p.update(d, key(&0), v, 0, false), -EINVAL);
        p.ncpu = 1;
        p.slots = 1;
        assert_eq!(p.update(d, core::ptr::null(), v, 0, false), -sys::ENOENT);
        assert_eq!(p.update(d, core::ptr::null(), v, 3, false), -EINVAL);
        assert_eq!(host_errno(), before);
    }
}

pub(crate) fn parallel_rounds(n: u32, rounds: u32, work: impl Fn(u32, u32) + Sync) {
    parallel(n, |worker| {
        for i in 0..rounds {
            work(worker, i);
        }
    });
}

#[test]
fn iterative_128_hop_tail_call_fits_small_stack() {
    use core::ptr::null;
    fn insn(op: u8, dst: u8, src: u8, off: i16, imm: i32) -> u64 {
        u64::from(op)
            | (u64::from(dst) << 8)
            | (u64::from(src) << 12)
            | (u64::from(off as u16) << 16)
            | (u64::from(imm as u32) << 32)
    }
    let modes: &[bool] = if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
        &[false, true]
    } else {
        &[false]
    };
    with_segment(true, || {
        for (i, &jit) in modes.iter().enumerate() {
            let (pa_id, prog_id) = (100 + i as i32 * 2, 101 + i as i32 * 2);
            let attr = MapAttr {
                ty: PROG_ARRAY,
                key_size: 4,
                value_size: 4,
                max_ents: 4,
                ..Default::default()
            };
            let pa = unsafe { bpftime_maps_create(pa_id, c"pa".as_ptr(), attr) };
            assert!(pa >= 0, "maps_create: {pa}");
            // Decrement remaining hops (ctx[0]), increment completed (ctx[1]), tail-call self.
            let mut code = [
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
            let mut p: ProgState = unsafe { core::mem::zeroed() };
            p.name = c"chain".as_ptr();
            p.data = code.as_mut_ptr().cast();
            p.count = code.len();
            unsafe {
                let vm = (*config_ptr()).vm_name.as_ptr();
                bpftime_rs_prog_init(&mut p, vm);
                p.fd = fd;
                p.ticket = fd_ticket(fd);
                for h in helper_entries(1).iter().chain(helper_entries(2)) {
                    register_helper(&mut p, h.id, h.name, h.func as Ptr);
                }
                assert_eq!(
                    bpftime_rs_load(&mut p, false, if jit { vm } else { null() }),
                    0
                );
            }
            let p_addr = (&raw const p) as usize;
            let handle = std::thread::Builder::new()
                .stack_size(128 * 1024)
                .spawn(move || {
                    let p = unsafe { &*(p_addr as *const ProgState) };
                    let mut cache: *const u8 = p_addr as *const u8;
                    let t = tls();
                    let saved = unsafe { core::mem::replace(&mut (*t).cache, &raw mut cache) };
                    for (hops, expected) in [(32u64, 32u64), (128, 128), (129, u64::MAX)] {
                        let mut ctx = [hops, 0, 0, 0, 0, 0, 0, 0, 0, 0];
                        let mut out = 0u64;
                        let rc = unsafe {
                            rs_exec(
                                p,
                                ctx.as_mut_ptr().cast(),
                                size_of_val(&ctx),
                                &mut out,
                                false,
                                null(),
                            )
                        };
                        assert_eq!(
                            (rc, out, ctx[1]),
                            (0, expected, hops),
                            "jit={jit} hops={hops}"
                        );
                    }
                    unsafe { (*t).cache = saved };
                })
                .unwrap_or_else(|e| panic!("thread failed: {e:?}"));
            handle
                .join()
                .unwrap_or_else(|e| panic!("thread failed: {e:?}"));
            unsafe { bpftime_rs_prog_unload(&mut p, true) };
            bpftime_close(fd);
            bpftime_close(pa);
        }
    });
}

#[test]
fn tail_call_error_logs_failing_target_and_keeps_preexec_fallback() {
    use core::ptr::null;
    fn insn(op: u8, dst: u8, src: u8, off: i16, imm: i32) -> u64 {
        u64::from(op)
            | (u64::from(dst) << 8)
            | (u64::from(src) << 12)
            | (u64::from(off as u16) << 16)
            | (u64::from(imm as u32) << 32)
    }
    with_segment(true, || {
        let attr = MapAttr {
            ty: PROG_ARRAY,
            key_size: 4,
            value_size: 4,
            max_ents: 4,
            ..Default::default()
        };
        let pa = unsafe { bpftime_maps_create(120, c"pa_err".as_ptr(), attr) };
        assert!(pa >= 0);
        // Caller tries slot 0 (empty first, then OOB target); falls back to r0 = 42.
        let mut caller_code = [
            insn(0xb7, 2, 0, 0, pa),
            insn(0xb7, 3, 0, 0, 0),
            insn(0x85, 0, 0, 0, 12),
            insn(0xb7, 0, 0, 0, 42),
            insn(0x95, 0, 0, 0, 0),
        ];
        // Target reads past the 64-byte context in interpreter mode.
        let mut bad_code = [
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
        let init =
            |p: &mut ProgState, name: *const core::ffi::c_char, code: &mut [u64], fd: i32| unsafe {
                *p = core::mem::zeroed();
                p.name = name;
                p.data = code.as_mut_ptr().cast();
                p.count = code.len();
                let vm = (*config_ptr()).vm_name.as_ptr();
                bpftime_rs_prog_init(p, vm);
                p.fd = fd;
                p.ticket = fd_ticket(fd);
                for h in helper_entries(1).iter().chain(helper_entries(2)) {
                    register_helper(p, h.id, h.name, h.func as Ptr);
                }
                assert_eq!(bpftime_rs_load(p, false, null()), 0);
            };
        let (mut caller, mut bad): (ProgState, ProgState) =
            unsafe { (core::mem::zeroed(), core::mem::zeroed()) };
        init(&mut caller, c"caller".as_ptr(), &mut caller_code, cfd);
        init(&mut bad, c"bad_target".as_ptr(), &mut bad_code, bfd);
        assert!(bpftime_vm::ebpf_toggle_bounds_check(
            unsafe { bad.vm.cast::<bpftime_vm::Vm>().as_mut() },
            true
        ));
        let mut ctx = [0u64; 10];
        let mut out = 0u64;
        // Pre-execution failure (empty PROG_ARRAY slot) resumes caller with r0 = 42.
        let rc = unsafe {
            rs_exec(
                &caller,
                ctx.as_mut_ptr().cast(),
                size_of_val(&ctx),
                &mut out,
                false,
                null(),
            )
        };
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

        let mut cache: *const u8 = (&raw const bad).cast();
        let t = tls();
        let saved = unsafe { core::mem::replace(&mut (*t).cache, &raw mut cache) };
        let rc = unsafe {
            rs_exec(
                &caller,
                ctx.as_mut_ptr().cast(),
                size_of_val(&ctx),
                &mut out,
                false,
                null(),
            )
        };
        unsafe { (*t).cache = saved };
        assert!(rc < 0, "expected runtime fault from target, got rc={rc}");
        assert_eq!(caller.exec_error_logged.load(Relaxed), 0);
        assert_eq!(bad.exec_error_logged.load(Relaxed), 1);
        unsafe {
            bpftime_rs_prog_unload(&mut caller, true);
            bpftime_rs_prog_unload(&mut bad, true);
        }
        bpftime_close(bfd);
        bpftime_close(cfd);
        bpftime_close(pa);
    });
}

#[cfg(target_os = "linux")]
pub(crate) unsafe fn getpagesize() -> i32 {
    crate::sys::raw::getpagesize()
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[test]
fn load_text_and_large_text() {
    use crate::aot_elf::Object;
    // ELF64 with one string table shared by sections and symbols.
    let mut elf = [0u8; 240 + 6 * 64];
    elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    elf[16..21].copy_from_slice(&[1, 0, 62, 0, 1]);
    (elf[40], elf[52]) = (240, 64);
    elf[58..64].copy_from_slice(&[64, 0, 6, 0, 1, 0]);
    let names = b"\0.rela.text\0.rela.ltext\0bpf_main\0_bpf_helper_ext_0014\0";
    elf[176..176 + names.len()].copy_from_slice(names);
    // Section 0 is null. All fields except flags fit in their low byte.
    let sections = [
        // name, type, flags, offset, size, link, info, entry size
        (0, 3, 0u32, 176, names.len() as u8, 0, 0, 0),
        (6, 1, 6, 64, 0, 0, 0, 0),             // .text
        (17, 1, 0x1000_0006, 64, 12, 0, 0, 0), // .ltext
        (0, 2, 0, 80, 72, 1, 1, 24),           // symbols
        (12, 4, 0x40, 152, 24, 4, 3, 24),      // .rela.ltext
    ];
    for (s, (name, kind, flags, off, size, link, info, stride)) in elf[240 + 64..]
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(sections)
    {
        s[8..12].copy_from_slice(&flags.to_le_bytes());
        (s[0], s[4], s[24], s[32], s[40], s[44], s[56]) =
            (name, kind, off, size, link, info, stride);
    }
    // bpf_main, helper 14, and R_X86_64_64 for the movabs immediate.
    (elf[104], elf[108], elf[110], elf[120]) = (24, 0x12, 3, 12);
    (elf[128], elf[132]) = (33, 0x10);
    (elf[152], elf[160], elf[164]) = (2, 1, 2);
    elf[64..66].copy_from_slice(&[0x48, 0xb8]); // movabs $helper, %rax
    elf[74..76].copy_from_slice(&[0xff, 0xe0]); // jmp *%rax

    extern "C" fn helper(_: Ptr, n: usize) -> u64 {
        n as u64 + 1
    }
    let run = |bytes: &[u8]| {
        let Some(vm) = (unsafe { bpftime_vm::ebpf_create(c"ubpf".as_ptr()).as_mut() }) else {
            panic!("failed to create vm");
        };
        unsafe {
            assert_eq!(vm.register(14, c"helper", helper as Ptr), 0);
            let entry = crate::load_aot_object(vm, bytes.as_ptr(), bytes.len());
            assert_eq!(entry.map(|f| f(core::ptr::null_mut(), 41)), Some(42));
            assert!(crate::load_aot_object(vm, bytes.as_ptr(), 1).is_none());
            bpftime_vm::ebpf_destroy(vm);
        }
    };
    run(&elf);
    const TEXT_SIZE: usize = 240 + 2 * 64 + 32;
    const RELA: usize = 240 + 5 * 64;
    // Truncated table, bad stride, duplicate text, and out-of-range section indices.
    assert!(Object::parse(&elf[..elf.len() - 1]).is_none());
    for (field, value) in [
        (TEXT_SIZE, 12),
        (RELA, 1),
        (RELA + 44, 2),
        (110, 2),
        (58, 8),
        (RELA + 44, 6),
        (RELA + 40, 6),
        (134, 6),
    ] {
        let mut bad = elf;
        bad[field] = value;
        assert!(Object::parse(&bad).is_none(), "field {field}");
    }
    // Even a correctly named .rela.text must not target the empty section.
    (elf[RELA], elf[RELA + 44]) = (1, 2);
    assert!(Object::parse(&elf).is_none());
    (elf[TEXT_SIZE], elf[TEXT_SIZE + 64], elf[110]) = (12, 0, 2);
    run(&elf);
}
