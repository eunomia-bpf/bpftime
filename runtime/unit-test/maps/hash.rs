// SPDX-License-Identifier: MIT
use super::*;

fn hash(k: u32) -> u64 {
    unsafe { bpftime_rs_hash_hash(ptr(&k), 4) }
}
fn count() -> u64 {
    unsafe { bpftime_rs_hash_count(bpftime_map_storage(FD)) }
}
fn encode(k: u32, phase: u32) -> u64 {
    let (hi, lo) = if phase == 0 {
        (0x0bad0000, k)
    } else {
        (0xf00d0000, k ^ 0x9e3779b9)
    };
    ((hi | (k & 0xffff) as u64) << 32) | lo as u64
}

#[test]
fn fixed_capacity_flags_and_large_keys() {
    in_shm(|| unsafe {
        let n = bpftime_rs_hash_next_pow2(10) as u64;
        assert!(n > 10);
        create(FD, attr(HASH, 4, 8, 10));
        let k = (0..)
            .find(|&k| hash(k) % n == n - 1)
            .unwrap_or_else(|| unreachable!());
        assert_eq!(put(FD, &k, &0x123456789abcdef0u64, ANY, false), 0);
        let mut first = 0u32;
        assert_eq!(bpftime_map_get_next_key(FD, null(), out(&mut first)), 0);
        assert_eq!(first, k);
        create(1, attr(HASH, 4, 8, 1));
        assert_eq!(put(1, &1, &11u64, ANY, false), 0);
        preserves_errno(|| {
            assert_eq!(put(1, &2, &11u64, ANY, false), -E2BIG);
            assert!(lookup(1, &2, false).is_null());
            for bad in [3, 1 << 32] {
                assert_eq!(put(1, &1, &22u64, bad, false), -EINVAL);
                assert_eq!(read::<u64>(lookup(1, &1, false)), 11);
            }
        });
        create(2, attr(HASH, 4096, 4, 16));
        let mut key = [0u64; 512];
        for round in 0..8 {
            for i in 0..=16u32 {
                key[511] = round * 16 + i as u64;
                assert_eq!(
                    put(2, &key, &i, NOEXIST, false),
                    if i == 16 { -E2BIG } else { 0 }
                );
            }
            for i in 0..16u32 {
                key[511] = round * 16 + i as u64;
                assert_eq!(read::<u32>(lookup(2, &key, false)), i);
                assert_eq!(delete(2, &key, false), 0);
            }
            assert_eq!(
                bpftime_map_get_next_key(2, null(), out(&mut key)),
                -ENOENT as i32
            );
        }
    });
}

#[test]
fn striped_publication_erase_and_refill() {
    in_shm(|| unsafe {
        create(FD, attr(HASH, 4, 8, 64));
        let observations = AtomicU32::new(0);
        race(
            4,
            |i| {
                for j in 0..48 {
                    let k = (j + i as u32 * 13) % 48;
                    let p = lookup(FD, &k, false);
                    if !p.is_null() {
                        let v = read::<u64>(p);
                        assert!(v == encode(k, 0) || v == encode(k, 1));
                        observations.fetch_add(1, Relaxed);
                    }
                }
            },
            || {
                parallel(4, |w| {
                    for round in 0..200 {
                        for k in w * 12..w * 12 + 12 {
                            assert_eq!(put(FD, &k, &encode(k, round & 1), ANY, true), 0);
                        }
                    }
                })
            },
        );
        assert!(observations.load(Relaxed) > 0);
        assert_eq!(count(), 48);
        for k in 0..48 {
            assert_eq!(read::<u64>(lookup(FD, &k, false)), encode(k, 1))
        }
        parallel(4, |w| {
            for k in (w..48).step_by(4) {
                // Distinct keys can share a nonblocking writer stripe.
                let mut rc = delete(FD, &k, false);
                for _ in 0..1024 {
                    if rc != -EBUSY {
                        break;
                    }
                    thread::yield_now();
                    rc = delete(FD, &k, false);
                }
                assert_eq!(rc, 0, "deleting key {k}");
            }
        });
        assert_eq!(count(), 0);
        for k in 0..48 {
            assert!(lookup(FD, &k, false).is_null())
        }
        for k in 0..48 {
            assert_eq!(put(FD, &k, &encode(k, 1), ANY, true), 0)
        }
        assert_eq!(count(), 48);
    });
}

#[test]
fn concurrent_helper_writes_to_one_key() {
    in_shm(|| unsafe {
        create(FD, attr(HASH, 4, 8, 1024));
        let before = bpftime_shm_lock_trylock_skips();
        parallel(4, |_| {
            for _ in 0..5000 {
                let rc = put(FD, &7u32, &42u64, ANY, false);
                assert!(rc == 0 || rc == -EBUSY);
                // Another writer can delete the shared key first.
                let rc = delete(FD, &7u32, false);
                assert!(rc == 0 || rc == -ENOENT || rc == -EBUSY);
            }
        });
        let drops = bpftime_shm_lock_trylock_skips() - before;
        assert!(drops < 400, "{drops} missed writes");
    });
}

#[test]
fn nonblocking_stripe_keeps_a_successful_writers_last_value() {
    in_shm(|| unsafe {
        create(FD, attr(HASH, 8, 8, 1));
        let update = |v: u64| put(FD, &1u64, &v, ANY, false);
        let lock = bpftime_map_lock(FD, 0);
        assert!(!lock.is_null() && bpftime_shm_lock_try_acquire(lock));
        let rc = update(0);
        bpftime_shm_lock_release(lock);
        assert_eq!(rc, -EBUSY);
        assert_eq!(count(), 0);
        let last = [const { core::sync::atomic::AtomicU64::new(0) }; 2];
        parallel(2, |w| {
            for i in 0..2000 {
                let v = encode(i, w);
                match update(v) {
                    0 => last[w as usize].store(v, Relaxed),
                    rc => assert_eq!(rc, -EBUSY),
                }
            }
        });
        assert_eq!(count(), 1);
        let v = read::<u64>(lookup(FD, &1u64, false));
        assert_ne!(v, 0);
        assert!(last.iter().any(|x| x.load(Relaxed) == v));
    });
}

#[test]
fn faulting_insert_and_erase_recover_stripe_but_count_leaked_slots() {
    in_shm(|| unsafe {
        let size = getpagesize() as u32 * 2;
        assert!(size >= 8192);
        let value = vec![0x5au8; size as usize];
        let insert = |k: u32, sys| {
            bpftime_map_update_elem_with_origin(FD, ptr(&k), value.as_ptr(), ANY, sys)
        };
        create(FD, attr(HASH, 4, size, 4));
        fault(ptr(&7), false);
        assert!(lookup(FD, &7, false).is_null());
        assert_eq!(insert(7, false), 0);
        assert_eq!(count(), 2);
        fault(ptr(&7), true);
        assert!(!lookup(FD, &7, false).is_null());
        assert_eq!(delete(FD, &7, false), 0);
        assert!(lookup(FD, &7, false).is_null());
        assert_eq!(count(), 1);
        for k in 0..3 {
            assert_eq!(insert(k, false), 0)
        }
        assert_eq!(insert(3, false), -E2BIG);
        assert_eq!(count(), 4);
        for cap in [1, 65] {
            bpftime_close(FD);
            create(FD, attr(LRU_HASH, 4, size, cap));
            for k in 0..cap {
                fault(ptr(&k), false)
            }
            assert_eq!(count(), cap as u64);
            assert_eq!(preserves_errno(|| insert(cap, true)), -ENOMEM);
        }
    });
}

#[test]
fn clock_eviction_and_hot_key_survival() {
    in_shm(|| unsafe {
        let insert = |k: u32| assert_eq!(put(FD, &k, &1u64, NOEXIST, false), 0);
        let present = |k: u32| !lookup(FD, &k, false).is_null();
        create(FD, attr(LRU_HASH, 4, 8, 8192));
        for k in 0..10240 {
            insert(k)
        }
        assert_eq!(keys(FD, 8192).len(), 8192);
        assert!((8192..10240).all(present));
        create(8, attr(LRU_HASH, 96, 8, 4));
        let big = |id: u64| {
            let mut k = [0u8; 96];
            k[..8].copy_from_slice(&id.to_ne_bytes());
            k[95] = id as u8 ^ 0x5a;
            k
        };
        for i in 0..6 {
            assert_eq!(put(8, &big(i), &(i * 100 + 7), NOEXIST, false), 0)
        }
        assert!(lookup(8, &big(0), false).is_null());
        assert_eq!(read::<u64>(lookup(8, &big(5), false)), 507);
        for retouch in [true, false] {
            bpftime_close(FD);
            create(FD, attr(LRU_HASH, 4, 8, 4096));
            for k in 0..24096 {
                if retouch && k >= 4096 && k % 64 == 0 {
                    for h in 0..512 {
                        present(h);
                    }
                }
                insert(k);
            }
            assert_eq!((0..512).all(present), retouch);
        }
    });
}

#[test]
fn clock_eviction_under_concurrent_touches_and_busy_victim_stripes() {
    in_shm(|| unsafe {
        for cap in [1, 2] {
            create(FD, attr(LRU_HASH, 4, 8, cap));
            let last = AtomicU32::new(cap - 1);
            let insert = |k: u32| assert_eq!(put(FD, &k, &1u64, ANY, false), 0);
            for k in 0..cap {
                insert(k)
            }
            race(
                1,
                |_| {
                    let k = last.load(Relaxed);
                    for d in 0..cap {
                        lookup(FD, &(k - d), false);
                    }
                },
                || {
                    for k in cap..cap + 200_000 {
                        insert(k);
                        last.store(k, Relaxed)
                    }
                },
            );
            bpftime_close(FD);
        }
        create(FD, attr(LRU_HASH, 4, 65536, 64));
        let value = vec![0x5au8; 65536];
        let update = |k: u32, f, sys| {
            bpftime_map_update_elem_with_origin(FD, ptr(&k), value.as_ptr(), f, sys)
        };
        let mut victims = (0..).filter(|&k| hash(k) & 63 == 0).take(63);
        let writer = victims.clone().next().unwrap_or_else(|| unreachable!());
        let mut candidate = 0;
        for k in &mut victims {
            assert_eq!(update(k, ANY, true), 0);
            candidate = k
        }
        let mut stream = (candidate + 1..).filter(|&k| hash(k) & 63 == 1);
        assert_eq!(
            update(stream.next().unwrap_or_else(|| unreachable!()), ANY, true),
            0
        );
        let started = AtomicBool::new(false);
        race(
            1,
            |_| {
                update(writer, EXIST, true);
                started.store(true, Relaxed)
            },
            || {
                while !started.load(Relaxed) {
                    thread::yield_now()
                }
                for k in stream.take(1000) {
                    let rc = update(k, ANY, false);
                    assert!(rc == 0 || rc == -EBUSY);
                }
            },
        );
    });
}

#[test]
fn per_cpu_lru_preserves_slices_and_reuses_storage() {
    in_shm(|| unsafe {
        create(FD, attr(LRU_PERCPU_HASH, 4, 3, 2));
        let n = bpftime_map_value_size_from_syscall(FD) as usize / 8;
        assert!(n > 0);
        let buf = vec![0x010203u64; n];
        let update = |k: u32, f| bpftime_map_update_elem(FD, ptr(&k), buf.as_ptr().cast(), f);
        assert_eq!(update(1, NOEXIST), 0);
        assert_eq!(update(2, ANY), 0);
        let (mut prev, mut leased) = (0, false);
        bpftime_vcpu_override_enter(n as i32 - 1, &mut prev, &mut leased);
        let cpu = my_sched_getcpu() as usize;
        assert!(cpu < n);
        let new = [4u8, 5, 6];
        assert_eq!(put(FD, &1, &new, EXIST, false), 0);
        assert!(!lookup(FD, &2, true).is_null());
        assert_eq!(put(FD, &3, &new, NOEXIST, false), 0);
        assert!(lookup(FD, &2, true).is_null());
        let p = lookup(FD, &3, true);
        assert!(!p.is_null());
        for i in 0..n {
            assert_eq!(
                p.add(i * 8).cast::<[u8; 3]>().read(),
                if i == cpu { new } else { [0; 3] }
            )
        }
        bpftime_vcpu_override_leave(prev, leased);
        let mut values = buf.clone();
        assert_eq!(
            bpftime_map_apply(FD, 3, ptr(&1), values.as_mut_ptr().cast(), 0, true),
            0
        );
        let base = bpftime_map_storage(FD);
        for k in 4..2000 {
            assert_eq!(update(k, ANY), 0)
        }
        assert_eq!(bpftime_map_storage(FD), base);
    });
}
