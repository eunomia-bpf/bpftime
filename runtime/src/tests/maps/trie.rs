// SPDX-License-Identifier: MIT
use super::*;

fn ip(bits: u32, bytes: [u8; 4]) -> [u32; 2] {
    [bits, u32::from_ne_bytes(bytes)]
}
fn count() -> u64 {
    unsafe { bpftime_runtime_rs_lpm_entry_count(bpftime_map_storage(FD)) }
}

#[test]
fn inline_values_are_distinct_stable_and_shared() {
    in_shm(|| unsafe {
        let (a, b) = (ip(32, [10, 0, 0, 1]), ip(32, [10, 0, 0, 2]));
        for size in [1, 64, 256, 2048] {
            create(FD, attr(LPM_TRIE, 8, size, 64));
            let store = |key: &[u32; 2], seed: u8| {
                let bytes: Vec<_> = (0..size).map(|i| seed.wrapping_add(i as u8)).collect();
                assert_eq!(
                    bpftime_map_update_elem_with_origin(FD, ptr(key), bytes.as_ptr(), ANY, false),
                    0
                );
                bytes
            };
            let (va, vb) = (store(&a, 7), store(&b, 99));
            let first = lookup(FD, &a, false);
            let second = lookup(FD, &b, false);
            assert!(!first.is_null() && !second.is_null());
            assert_ne!(first, second);
            let bytes = |p| core::slice::from_raw_parts(p, size as usize);
            assert_eq!(bytes(first), va);
            assert_eq!(bytes(second), vb);
            assert_eq!(first, lookup(FD, &a, false));
            let other = thread::spawn(move || lookup(FD, &a, false) as usize);
            assert_eq!(
                other
                    .join()
                    .unwrap_or_else(|e| std::panic::resume_unwind(e)),
                first as usize
            );
            let updated = store(&a, 55);
            assert_eq!(bytes(first), updated);
            bpftime_close(FD);
        }
        create(FD, attr(LPM_TRIE, 8, 32, 64));
        bpftime_destroy_global_shm();
        wait(
            child(|| {
                alarm(2);
                bpftime_initialize_global_shm(1);
                assert_ne!(bpftime_is_map_fd(FD), 0);
                let k = ip(24, [192, 168, 1, 0]);
                let v = core::array::from_fn::<_, 32, _>(|i| 17 + i as u8);
                assert_eq!(put(FD, &k, &v, ANY, false), 0);
                let p = bpftime_runtime_rs_lpm_lookup(bpftime_map_storage(FD), ptr(&k), null_mut());
                assert_eq!(read::<[u8; 32]>(p), v);
            }),
            0,
        );
    });
}

#[test]
fn prefix_boundaries_and_first_key() {
    in_shm(|| unsafe {
        for width in [1, 3, 4, 5, 7, 8, 9, 12, 13, 16, 20, 32] {
            let bits = width * 8;
            create(FD, attr(LPM_TRIE, width + 4, 4, bits + 8));
            let key = |len: u32, fill: u8| {
                let mut k = [fill; 36];
                k[..4].copy_from_slice(&len.to_ne_bytes());
                k
            };
            let flip = |k: &mut [u8; 36], b: u32| k[4 + b as usize / 8] ^= 0x80 >> (b % 8);
            let default = 100_000 + width;
            let root = key(0, 0xaa);
            assert_eq!(put(FD, &root, &default, NOEXIST, true), 0);
            let lens = [1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128];
            let prefixes = lens.into_iter().filter(|&n| n < bits).chain([bits]);
            for n in prefixes.clone() {
                let mut k = key(n, 0x55);
                for b in n..bits {
                    flip(&mut k, b)
                }
                assert_eq!(put(FD, &k, &n, NOEXIST, true), 0);
            }
            for b in 0..=bits {
                let mut probe = key(bits, 0x55);
                if b < bits {
                    flip(&mut probe, b)
                }
                let want = prefixes.clone().rfind(|&n| n <= b).unwrap_or(default);
                assert_eq!(read::<u32>(lookup(FD, &probe, false)), want);
            }
            let mut first = [0u8; 36];
            assert_eq!(
                bpftime_runtime_rs_lpm_next_key(bpftime_map_storage(FD), null(), out(&mut first)),
                0
            );
            let n = width as usize + 4;
            assert_eq!(&first[..n], &root[..n]);
            bpftime_close(FD);
        }
    });
}

#[test]
fn lock_free_lookup_during_prefix_churn() {
    in_shm(|| unsafe {
        create(FD, attr(LPM_TRIE, 8, 4, 1024));
        let add = |k, v: u32| assert_eq!(put(FD, &k, &v, ANY, false), 0);
        add(ip(8, [10, 0, 0, 0]), 8);
        add(ip(16, [10, 1, 0, 0]), 16);
        let churn = [
            (ip(24, [10, 1, 5, 0]), 24),
            (ip(28, [10, 1, 5, 0]), 28),
            (ip(32, [10, 1, 5, 7]), 32),
            (ip(24, [10, 1, 4, 0]), 1024),
            (ip(17, [10, 1, 128, 0]), 17),
        ];
        let probes = [
            (ip(32, [10, 1, 5, 7]), &[16, 24, 28, 32][..]),
            (ip(32, [10, 1, 4, 9]), &[16, 1024]),
            (ip(32, [10, 3, 0, 1]), &[8]),
        ];
        let skips = bpftime_shm_lock_trylock_skips();
        let seen = AtomicBool::new(false);
        race(
            4,
            |_| {
                for (k, allowed) in &probes {
                    let start = Instant::now();
                    let v = read::<u32>(lookup(FD, k, false));
                    // A reader delayed across recycling may see another published value.
                    assert!(
                        allowed.contains(&v)
                            || (start.elapsed() >= Duration::from_micros(20)
                                && [8, 16, 17, 24, 28, 32, 1024].contains(&v)),
                        "{k:?}: {v}"
                    );
                }
                seen.store(true, Relaxed);
            },
            || {
                for round in 0..20_000 {
                    for (k, v) in churn {
                        add(k, v)
                    }
                    for i in 0..churn.len() {
                        let j = if round % 2 == 1 {
                            i
                        } else {
                            churn.len() - 1 - i
                        };
                        assert_eq!(delete(FD, &churn[j].0, false), 0);
                    }
                }
            },
        );
        assert!(seen.load(Relaxed));
        assert_eq!(bpftime_shm_lock_trylock_skips(), skips);
        assert_eq!(count(), 2);
        assert_eq!(read::<u32>(lookup(FD, &probes[0].0, false)), 16);
    });
}

#[test]
fn same_process_readers_and_wide_keys() {
    in_shm(|| unsafe {
        create(FD, attr(LPM_TRIE, 8, 4, 100));
        let sub = ip(24, [192, 168, 1, 0]);
        assert_eq!(put(FD, &ip(16, [192, 168, 0, 0]), &1, ANY, true), 0);
        assert_eq!(put(FD, &sub, &2, ANY, true), 0);
        let skips = bpftime_shm_lock_trylock_skips();
        race(
            1,
            |_| assert_eq!(put(FD, &sub, &2, EXIST, false), 0),
            || {
                parallel(8, |_| {
                    for _ in 0..50_000 {
                        assert_eq!(read::<u32>(lookup(FD, &ip(32, [192, 168, 1, 7]), false)), 2);
                    }
                })
            },
        );
        assert_eq!(bpftime_shm_lock_trylock_skips(), skips);
        bpftime_close(FD);
        create(FD, attr(LPM_TRIE, 16, 4, 512));
        let key = |bits, pid: u32, addr: u64| {
            [
                bits,
                pid.to_be(),
                ((addr >> 32) as u32).to_be(),
                (addr as u32).to_be(),
            ]
        };
        let base = key(48, 42, 0x7f0000000000);
        let sub = key(80, 42, 0x7f0012340000);
        let probe = key(96, 42, 0x7f0012340567);
        assert_eq!(put(FD, &base, &1, ANY, true), 0);
        assert_eq!(put(FD, &sub, &2, ANY, true), 0);
        let seq = AtomicU32::new(0);
        race(
            1,
            |_| {
                let i = seq.fetch_add(1, Relaxed);
                let k = key(80, 99, 0x7e0000000000 + ((i as u64 % 64) << 16));
                assert_eq!(put(FD, &k, &(i + 10), ANY, true), 0);
                assert_eq!(delete(FD, &k, true), 0);
                assert_eq!(put(FD, &sub, &2, EXIST, true), 0);
            },
            || {
                parallel(4, |_| {
                    for i in 0..40_000 {
                        assert!(matches!(read::<u32>(lookup(FD, &probe, false)), 1 | 2));
                        if i % 256 == 0 {
                            let mut next = [0u32; 4];
                            if bpftime_runtime_rs_lpm_next_key(
                                bpftime_map_storage(FD),
                                null(),
                                out(&mut next),
                            ) == 0
                            {
                                assert!(next[0] <= 96);
                            }
                        }
                    }
                })
            },
        );
    });
}

#[test]
fn dead_writer_preserves_fallback_and_full_capacity() {
    in_shm(|| unsafe {
        let size = getpagesize() as u32 * 2;
        assert!(size >= 8192);
        create(FD, attr(LPM_TRIE, 8, size, 8));
        let bytes = vec![0x5au8; size as usize];
        let add = |k, f| bpftime_map_update_elem_with_origin(FD, ptr(&k), bytes.as_ptr(), f, false);
        let (base, sub) = (ip(8, [10, 0, 0, 0]), ip(16, [10, 1, 0, 0]));
        assert_eq!(add(base, ANY), 0);
        fault(ptr(&sub), false);
        assert_eq!(count(), 1);
        assert!(!lookup(FD, &sub, false).is_null());
        assert_eq!(add(sub, ANY), 0);
        assert!(!lookup(FD, &ip(32, [10, 1, 2, 3]), false).is_null());
        assert_eq!(delete(FD, &sub, false), 0);
        assert_eq!(delete(FD, &base, true), 0);
        assert_eq!(count(), 0);
        let key = |i| ip(32, [10, 2, 0, i]);
        for i in 0..8 {
            assert_eq!(add(key(i), NOEXIST), 0)
        }
        assert_eq!(preserves_errno(|| add(ip(32, [10, 3, 0, 0]), ANY)), -ENOSPC);
        for i in 0..8 {
            assert!(!lookup(FD, &key(i), false).is_null())
        }
    });
}
