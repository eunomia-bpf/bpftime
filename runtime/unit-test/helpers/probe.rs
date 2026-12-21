// SPDX-License-Identifier: MIT
use super::*;

unsafe fn read(dst: usize, src: usize, len: isize) -> i64 {
    bpftime_probe_read(dst, len, src, 0, 0)
}
unsafe fn write(dst: usize, src: usize, len: isize) -> i64 {
    bpftime_probe_write_user(dst, src, len, 0, 0)
}

unsafe fn pages(count: usize, body: impl FnOnce(usize, usize)) {
    let n = getpagesize() as usize;
    const ANON: i32 = if cfg!(target_os = "linux") {
        0x20
    } else {
        0x1000
    };
    let p = mmap(null_mut(), (count + 2) * n, 0, ANON | 2, -1, 0);
    assert_ne!(p as isize, -1);
    assert_eq!(mprotect(p.add(n), count * n, 3), 0);
    body(p.add(n) as usize, n);
    assert_eq!(munmap(p, (count + 2) * n), 0);
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn task_helpers_share_only_the_calling_threads_storage() {
    use sys::task::{SIZE, STACK, TASK};
    isolated(|| unsafe {
        // Native fixtures register the host BTF layout. Without them the
        // synthetic stack field uses the fallback offset.
        let (mut stack, mut tp, mut pid, mut tgid) = (-1, -1, -1, -1);
        kernel_layout(&mut stack, &mut tp, &mut pid, &mut tgid);
        let stack = usize::try_from(stack)
            .ok()
            .filter(|&n| n <= SIZE - 8)
            .unwrap_or(4096);
        sys::task::prepare();
        let check = || {
            assert_eq!(current_task_addr(0, 0, 0, 0, 0), TASK as u64);
            let base = bpftime_get_current_task(0, 0, 0, 0, 0) as usize;
            assert_ne!(base, 0);
            assert!(sys::task::contains(base, SIZE));
            for (pos, value) in [
                (sys::task::tp_offset() as usize, sys::task::tp() as usize),
                (stack, STACK),
            ] {
                assert!(pos <= SIZE - 8);
                for src in [TASK + pos, base + pos] {
                    let mut word = !value;
                    assert_eq!(read(&raw mut word as usize, src, 8), 0);
                    assert_eq!(word, value);
                }
            }
            base
        };
        let base = check();
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut byte = 0u8;
                assert_eq!(
                    bpftime_probe_read(&raw mut byte as usize, 1, TASK, 0, 0),
                    -EFAULT
                );
                assert_ne!(base, check());
            });
        });
        assert_eq!(bpftime_get_current_task(0, 0, 0, 0, 0) as usize, base);
        let mut buf = [0xab_u8; 8];
        let dst = buf.as_mut_ptr() as usize;
        for end in [STACK, STACK + SIZE] {
            assert_eq!(bpftime_probe_read(dst, 8, end - 7, 0, 0), -EFAULT);
            assert_eq!(bpftime_probe_read(dst, 8, end - 8, 0, 0), 0);
            assert_eq!(buf, [0; 8]);
        }
        assert_eq!(write(base + SIZE - 3, b"abc".as_ptr() as usize, 3), 0);
        let read = |n| bpf_probe_read_str(dst, n, (STACK - 3) as u64, 0, 0);
        assert_eq!(read(3), 3);
        assert_eq!(&buf[..3], b"ab\0");
        assert_eq!(read(8), -EFAULT);
        assert_eq!(buf, [0; 8]);
        assert_eq!(bpf_probe_read_str(dst, 8, STACK as u64, 0, 0), 1);
    });
}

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
            assert_eq!(bpftime_strncmp(s, 8, a), 0);
            assert_eq!(bpftime_strncmp(core::ptr::null(), 1, a), -EINVAL);
            s.add(1).write(b'b');
            buf.fill(b'x');
            assert_eq!(copy(d, 8, s as u64), -EFAULT);
            assert_eq!(buf, [0; 8]);
        });
    }
}

#[test]
fn preserves_sigsegv_handlers() {
    const SEGV: i32 = 11;
    static COUNT: AtomicI32 = AtomicI32::new(0);
    extern "C" fn first(_: i32) {
        COUNT.fetch_add(1, SeqCst);
    }
    extern "C" fn second(_: i32) {
        COUNT.fetch_add(2, SeqCst);
    }
    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn raise(sig: i32) -> i32;
    }
    isolated(|| unsafe {
        let probe = || {
            let mut dst = 0i32;
            read((&raw mut dst) as usize, (&1i32 as *const _) as usize, 4) == 0 && dst == 1
        };
        assert!(probe());
        child(|| signal(SEGV, 0) != usize::MAX && probe() && signal(SEGV, 0) == 0);
        assert_ne!(signal(SEGV, first as *const () as usize), usize::MAX);
        assert!(probe());
        assert_eq!(thread::spawn(|| raise(SEGV)).join().unwrap(), 0);
        assert_eq!(COUNT.load(SeqCst), 1);
        assert_ne!(signal(SEGV, second as *const () as usize), usize::MAX);
        assert!(probe());
        assert_eq!(raise(SEGV), 0);
        assert_eq!(COUNT.load(SeqCst), 3);
    })
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod window {
    use super::*;

    fn event(body: impl FnOnce()) {
        unsafe {
            let state = sys::task::bpftime_callback_state();
            (*state).depth += 1;
            (*state).generation += 1;
            assert!(callback_active());
            body();
            (*state).depth -= 1;
        }
    }
    fn checked(body: impl FnOnce()) {
        if option_env!("BPFTIME_CHECK_READ") != Some("0") {
            isolated(body)
        }
    }

    #[test]
    fn descending_reads_and_page_bounds() {
        checked(|| unsafe {
            pages(1, |p, n| {
                let mut buf = [0u64; 128];
                let d = buf.as_mut_ptr() as usize;
                let slot = |i: usize| p + 8 * i;
                let load = |i| {
                    assert_eq!(read(d, slot(i), 8), 0);
                    (d as *const u64).read()
                };
                let store = |i, v| (slot(i) as *mut u64).write(v);
                let cfg = bpftime_config();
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
                    for (src, len) in [(end, 8), (end - 8, 16), (end - 16, 32), (0, 16), (4096, 16)]
                    {
                        assert_eq!(read(d, src, len), -EFAULT);
                    }
                });
                *(p as *mut u8) ^= 0x5a;
                assert_eq!(load(0) as u8, 7 ^ 0x5a);
            })
        })
    }

    #[test]
    fn snapshots_and_write_invalidation() {
        checked(|| unsafe {
            pages(1, |s, _| {
                let mut dst = [0u64; 4];
                let d = dst.as_mut_ptr() as usize;
                let src = s as *mut [u64; 4];
                src.write([7, 8, 0, 0]);
                assert_eq!(read(d, s, 16), 0);
                assert_eq!(&dst[..2], &[7, 8]);
                event(|| {
                    assert_eq!(preserves_errno(12345, || read(1, s, 16)), -EFAULT);
                    src.write([1, 2, 3, 4]);
                    assert_eq!(read(d, s, 16), 0);
                    assert_eq!(&dst[..2], &[1, 2]);
                    assert_eq!(read(0, s, 16), -EFAULT);
                });
                for len in [16, 32] {
                    src.write([1, 2, 3, 4]);
                    event(|| {
                        assert_eq!(read(d, s, len), 0);
                        assert_eq!(dst[0], 1);
                        (*src)[0] = 99;
                        dst.fill(0);
                        assert_eq!(read(d, s, len), 0);
                        assert_eq!(dst[0], 1);
                    });
                    assert_eq!(read(d, s, len), 0);
                    assert_eq!(dst[0], 99);
                    (*src)[0] = 77;
                    event(|| {
                        assert_eq!(read(d, s, len), 0);
                        assert_eq!(dst[0], 77);
                        let next = [33u64, 44];
                        assert_eq!(write(s, next.as_ptr() as usize, 16), 0);
                        assert_eq!(read(d, s, 16), 0);
                        assert_eq!(&dst[..2], &next);
                    });
                }
            })
        })
    }

    #[inline(never)]
    unsafe fn dirty_stack() {
        let mut scrub = [0u64; 64];
        for word in &mut scrub {
            core::ptr::write_volatile(word, 0x7fffdead00000000);
        }
    }
    #[test]
    fn exact_copies_and_full_width_flags() {
        checked(|| unsafe {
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
        })
    }

    #[test]
    fn independent_threads() {
        checked(|| {
            thread::scope(|scope| {
                for t in 0..8 {
                    scope.spawn(move || unsafe {
                        let src: [u64; 64] = core::array::from_fn(|i| t * 1000 + i as u64);
                        let mut dst = [0u64; 2];
                        for _ in 0..2000 {
                            event(|| {
                                for pair in src.as_chunks::<2>().0 {
                                    assert_eq!(
                                        read(dst.as_mut_ptr() as usize, pair.as_ptr() as usize, 16),
                                        0
                                    );
                                    assert_eq!(&dst, pair);
                                }
                            });
                        }
                    });
                }
            })
        })
    }
}
