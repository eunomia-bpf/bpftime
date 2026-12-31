// SPDX-License-Identifier: MIT
use super::*;
use crate::tests::pages;

unsafe fn read(dst: usize, src: usize, len: isize) -> i64 {
    unsafe { probe(dst, len as usize, src) }
}
pub(super) unsafe fn write(dst: usize, src: usize, len: isize) -> i64 {
    unsafe { probe_write_user(dst, src, len, 0, 0) }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fixture! { isolated, task_probes_read_the_calling_thread, || unsafe {
    let helper = |id| {
        let f = helper_entries(1).iter().find(|h| h.id == id).expect("find").func;
        core::mem::transmute::<_, unsafe extern "C" fn(u64, u64, u64, u64, u64) -> u64>(f)
    };
    let check = move |tid, pid, tp| {
        let address = helper(35)(0, 0, 0, 0, 0);
        assert_ne!(address, 0);
        assert_eq!(address, helper(158)(0, 0, 0, 0, 0));
        let mut copy = TaskStruct::default();
        let size = size_of::<TaskStruct>() as u64;
        assert_eq!(helper(113)(&raw mut copy as u64, size, address, 0, 0), 0);
        for task in [&copy, &*(address as *const TaskStruct)] {
            assert_eq!((task.pid, task.tgid), (tid, pid));
            assert_eq!((task.thread.fsbase, task.thread.uw.tp_value), (tp, tp));
            assert_eq!(task.group_leader, address as usize);
            assert_eq!(task.stack, crate::ZERO_STACK.as_ptr() as usize);
            assert_eq!(task.stack % crate::tests::getpagesize() as usize, 0);
            let sample_ref = thread_state().expect("get").sample.get().as_ref();
            assert_eq!(task.flags, sample_ref.map_or(0, |row| row.task_flags));
            if let Some(row) = sample_ref.filter(|row| row.nr_threads > 0) {
                let mut count = 0u32;
                assert_eq!((read(core::ptr::from_mut(&mut count) as usize, task.signal + 4, 4), count), (0, row.nr_threads));
                assert_eq!(write(task.signal, core::ptr::from_ref(&count) as usize, 4), -sys::EPERM);
            } else {
                assert_eq!(task.signal, 0);
            }
        }
    };
    // Fill the entire table with live claims, then force every worker
    // below to reclaim a dead owner's slot before its first callback.
    thread::spawn(move || {
        sys::task::fill_slots();
        assert_eq!(current_task(), 0);
        assert!(with_window(|| sys::task::bpftime_callback_state().is_null()));
        child(|| {
            check(sys::os::tid(), process::id(), sys::task::tp());
            true
        });
    }).join().expect("join");
    const WORKERS: usize = 4096;
    let ready = std::sync::Barrier::new(WORKERS);
    crate::tests::parallel(WORKERS as u32, |i| {
        let slot = sys::task::scratch_cell().expect("ok");
        slot.set(i as i32);
        ready.wait();
        let c = sys::task::bpftime_callback_state();
        assert!(!c.is_null());
        assert_eq!((*c).depth, 0);
        (*c).depth = 1;
        let exec = execution_tls().expect("ok");
        assert!(exec.enter(false));
        override_vcpu(i as i32);
        check(sys::os::tid(), process::id(), sys::task::tp());
        let sample = PerfSample {
            pid: 123, tid: i as i32 + 1, fsbase: 0x12345678 + i as u64,
            task_flags: 0x400000, nr_threads: i + 1, ..Default::default()
        };
        let state = thread_state().expect("ok");
        state.sample.set(&sample);
        check(i + 1, 123, sample.fsbase);
        state.sample.set(core::ptr::null());
        check(sys::os::tid(), process::id(), sys::task::tp());
        assert!(callback_active());
        assert_eq!(my_sched_getcpu(), i as i32);
        assert_eq!(sys::task::scratch_cell().expect("ok").as_ptr(), slot.as_ptr());
        assert_eq!(slot.get(), i as i32);
        exec.leave();
        (*c).depth = 0;
    });
}}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fixture!(shared, current_task_requires_builtin_btf, || unsafe {
    let config = config_ptr();
    (*config).external_btf = true;
    assert_eq!(current_task(), 0);
    (*config).external_btf = false;
    let buf = &shm::session::TASK_BUFS[sys::task::slot_index().expect("shm")];
    assert_eq!(current_task(), buf.0.get() as u64);
});

fixture!(isolated, probe_writes_preserve_runtime_tables, || unsafe {
    let preceding = core::ptr::from_ref(&PROCESS) as usize - 1;
    assert!(!overlaps(preceding, 1, &PROCESS));
    assert!(overlaps(preceding, 2, &PROCESS));
    let buf = &shm::session::TASK_BUFS[sys::task::slot_index().expect("shm")];
    let task = &raw mut (*buf.0.get().cast::<shm::session::TaskBuf>()).0;
    for dst in [
        (&raw mut (*task).comm).cast::<u8>(),
        task.add(1).cast(),
        PROCESS.path.get().cast(),
    ] {
        let before = dst.read();
        let value = !before;
        assert_eq!(write(dst as usize, &raw const value as usize, 1), -EFAULT);
        assert_eq!(dst.read(), before);
    }
});

#[test]
fn copy_and_faults() {
    unsafe {
        let src = [1, 2, 3, 4i32];
        let mut dst = [0i32; 4];
        let (d, s) = (dst.as_mut_ptr() as usize, src.as_ptr() as usize);
        for copy in [read, write] {
            dst.fill(0);
            assert_eq!(copy(d, s, 16), 0);
            assert_eq!(dst, src);
            assert_eq!(copy(d, s, -1), -EFAULT);
        }
        assert_eq!(read(d, 0, -1), -EFAULT);
        if option_env!("BPFTIME_CHECK_READ") != Some("0") {
            for (to, from) in [(d, 0), (0, 0), (0, s)] {
                assert_eq!(read(to, from, 16), -EFAULT);
            }
        }
        if option_env!("BPFTIME_CHECK_WRITE") != Some("0") {
            assert_eq!(preserves_errno(2, || write(1, s, 16)), -EFAULT);
            assert_eq!(write(0, s, 16), -EFAULT);
            assert_eq!(write(d, 0, 16), -EFAULT);
        }
    }
}

#[test]
fn strings_at_guard_page() {
    unsafe {
        let mut buf = [b'x'; 8];
        let d = buf.as_mut_ptr() as usize;
        let text = c"text".as_ptr() as u64;
        let copy = |to, n, src| bpf_probe_read_str(to, n, src, 0, 0);
        assert_eq!(copy(d, 8, text), 5);
        assert_eq!(&buf[..5], b"text\0");
        buf.fill(b'x');
        assert_eq!(copy(d, 3, text), 3);
        assert_eq!(&buf[..3], b"te\0");
        assert_eq!(copy(d, 0, text), 0);
        if option_env!("BPFTIME_CHECK_READ") == Some("0") {
            assert_eq!(copy(0, 1, text), -EINVAL);
            return;
        }
        buf.fill(b'x');
        assert_eq!(copy(d, 8, 0), -EFAULT);
        assert_eq!(buf[0], 0);
        assert_eq!(copy(0, 8, text), -EFAULT);
        pages(1, |p, n| {
            let s = (p + n - 2) as *mut u8;
            s.write(b'a');
            assert_eq!(copy(d, 8, s as u64), 2);
            assert_eq!(&buf[..2], b"a\0");
            let a = c"a".as_ptr().cast();
            assert_eq!(strncmp(s, 8, a), 0);
            assert_eq!(strncmp(core::ptr::null(), 1, a), -EINVAL);
            s.add(1).write(b'b');
            buf.fill(b'x');
            assert_eq!(copy(d, 8, s as u64), -EFAULT);
            assert_eq!(buf, [0; 8]);
        });
    }
}

fixture!(isolated, preserves_sigsegv_handlers, || unsafe {
    const SEGV: i32 = 11;
    static COUNT: AtomicI32 = AtomicI32::new(0);
    extern "C" fn first(_: i32) {
        COUNT.fetch_add(1, SeqCst);
    }
    extern "C" fn second(_: i32) {
        COUNT.fetch_add(2, SeqCst);
    }
    use crate::tests::{raise, signal};
    let probe = || {
        let mut dst = 0i32;
        read((&raw mut dst) as usize, (&1i32 as *const _) as usize, 4) == 0 && dst == 1
    };
    assert!(probe());
    child(|| signal(SEGV, 0) != usize::MAX && probe() && signal(SEGV, 0) == 0);
    assert_ne!(signal(SEGV, first as *const () as usize), usize::MAX);
    assert!(probe());
    assert_eq!(thread::spawn(|| raise(SEGV)).join().expect("join"), 0);
    assert_eq!(COUNT.load(SeqCst), 1);
    assert_ne!(signal(SEGV, second as *const () as usize), usize::MAX);
    assert!(probe());
    assert_eq!(raise(SEGV), 0);
    assert_eq!(COUNT.load(SeqCst), 3);
});

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod window {
    use super::*;

    fn event(body: impl FnOnce()) {
        unsafe {
            let state = sys::task::bpftime_callback_state();
            assert!(!state.is_null());
            #[cfg(map_fixtures)]
            {
                extern "C" {
                    fn enter_callback() -> bool;
                }
                assert!(enter_callback());
            }
            #[cfg(not(map_fixtures))]
            {
                (*state).depth += 1;
                (*state).generation += 1;
            }
            assert!(callback_active());
            with_window(body);
            (*state).depth -= 1;
        }
    }
    fn checked(body: impl FnOnce()) {
        if option_env!("BPFTIME_CHECK_READ") != Some("0") {
            isolated(body)
        }
    }

    fixture!(checked, descending_reads_and_page_bounds, || unsafe {
        pages(1, |p, n| {
            let mut buf = [0u64; 128];
            let d = buf.as_mut_ptr() as usize;
            let slot = |i: usize| p + 8 * i;
            let load = |i| {
                assert_eq!(read(d, slot(i), 8), 0);
                (d as *const u64).read()
            };
            let store = |i, v| (slot(i) as *mut u64).write(v);
            let cfg = config_ptr();
            cfg.write(crate::config::defaults(b"", b""));
            event(|| {
                assert_eq!(load(255), 0);
                for i in [254, 253, 256] {
                    store(i, 1);
                }
                for i in [256, 254, 253, 231] {
                    assert_eq!(load(i), 0);
                }
                store(207, 2);
                assert_eq!(load(207), 0);
                assert_eq!(read(d, slot(300), 1024), 0);
                assert_eq!(load(270), 0);
                store(246, 5);
                assert_eq!(load(246), 0);
            });
            event(|| {
                assert_eq!(load(207), 2);
                (*cfg).probe_read_window_bytes = 0;
                store(207, 3);
                assert_eq!(load(207), 3);
            });
            (*cfg).probe_read_window_bytes = 512;
            (*cfg).probe_read_lookbehind_bytes = 0;
            event(|| {
                assert_eq!(load(255), 0);
                store(254, 4);
                assert_eq!(load(254), 4);
            });
            cfg.write(crate::config::defaults(b"", b""));
            let end = p + n;
            for i in 0..n {
                ((p + i) as *mut u8).write((i * 31 + 7) as u8);
            }
            event(|| {
                for (off, len) in [(0, 16), (8, 16), (24, 8), (n - 16, 16), (n - 8, 8)] {
                    (d as *mut u8).write_bytes(0, 32);
                    assert_eq!(read(d, p + off, len), 0);
                    let bytes = |a| core::slice::from_raw_parts(a as *const u8, len as usize);
                    assert_eq!(bytes(d), bytes(p + off));
                }
                for (src, len) in [(end, 8), (end - 8, 16), (end - 16, 32), (0, 16), (4096, 16)] {
                    assert_eq!(read(d, src, len), -EFAULT);
                }
            });
            *(p as *mut u8) ^= 0x5a;
            assert_eq!(load(0) as u8, 7 ^ 0x5a);
        })
    });

    fixture!(checked, snapshots_and_write_invalidation, || unsafe {
        pages(1, |s, _| {
            let mut dst = [0u64; 4];
            let src = s as *mut [u64; 4];
            let check = |dst: &mut [u64; 4], len, expected: &[u64]| {
                assert_eq!(read(dst.as_mut_ptr() as usize, s, len), 0);
                assert_eq!(&dst[..expected.len()], expected);
            };
            src.write([7, 8, 0, 0]);
            check(&mut dst, 16, &[7, 8]);
            event(|| {
                assert_eq!(preserves_errno(12345, || read(1, s, 16)), -EFAULT);
                src.write([1, 2, 3, 4]);
                check(&mut dst, 16, &[1, 2]);
                // Cached window hits still reject invalid, read-only, and guard-page destinations.
                for bad in [0, 0x10000, ZERO_STACK.as_ptr() as usize, s + 4096] {
                    assert_eq!(read(bad, s, 16), -EFAULT);
                }
                check(&mut dst, 16, &[1, 2]);
            });
            // Straddling from a kernel-verified writable page into an adjacent guard page faults cleanly.
            event(|| {
                assert_eq!(read(s + 256, s, 8), 0);
                assert_eq!(read(s + 4092, s, 8), -EFAULT);
            });
            for len in [16, 32] {
                src.write([1, 2, 3, 4]);
                event(|| {
                    check(&mut dst, len, &[1]);
                    (*src)[0] = 99;
                    dst.fill(0);
                    check(&mut dst, len, &[1]);
                });
                check(&mut dst, len, &[99]);
                (*src)[0] = 77;
                event(|| {
                    check(&mut dst, len, &[77]);
                    let next = [33u64, 44];
                    assert_eq!(write(s, next.as_ptr() as usize, 16), 0);
                    check(&mut dst, 16, &next);
                });
            }
        })
    });

    #[inline(never)]
    unsafe fn dirty_stack() {
        let mut scrub = [0u64; 64];
        for word in &mut scrub {
            unsafe { core::ptr::write_volatile(word, 0x7fffdead00000000) };
        }
    }
    fixture!(checked, exact_copies_and_full_width_flags, || unsafe {
        pages(2, |p, n| {
            let mut dst = [0u8; 8192];
            let d = dst.as_mut_ptr() as usize;
            let src = core::slice::from_raw_parts_mut(p as *mut u8, 8192);
            for (i, b) in src.iter_mut().enumerate() {
                *b = (i * 31 + 7) as u8;
            }
            event(|| {
                for len in [16, 8192, 16] {
                    dst.fill(0);
                    assert_eq!(read(d, p, len as isize), 0);
                    assert_eq!(dst[..len], src[..len]);
                }
            });
            let a = p + 64;
            let b = a + n;
            let check = |s, val| {
                (s as *mut u64).write(val);
                dirty_stack();
                assert_eq!(read(d, s, 8), 0);
                assert_eq!((d as *const u64).read_unaligned(), val);
            };
            check(a, 0x1122334455667788);
            event(|| {
                check(a, 0x1122334455667788);
                check(b, 0x8877665544332211);
            });
            let v = 0xaabbccddeeff0011u64;
            dirty_stack();
            assert_eq!(write(a, (&raw const v) as usize, 8), 0);
            assert_eq!((a as *const u64).read(), v);
        })
    });

    fixture!(checked, independent_threads, || {
        crate::tests::parallel(8, |t| unsafe {
            let src: [u64; 64] = core::array::from_fn(|i| t as u64 * 1000 + i as u64);
            let mut dst = [0u64; 2];
            for _ in 0..2000 {
                event(|| {
                    for pair in src.as_chunks::<2>().0 {
                        let to = dst.as_mut_ptr() as usize;
                        assert_eq!(read(to, pair.as_ptr() as usize, 16), 0);
                        assert_eq!(&dst, pair);
                    }
                });
            }
        })
    });
}
