// SPDX-License-Identifier: MIT
use super::*;

fn hash(k: u32) -> u64 {
    hash_bytes(&k.to_ne_bytes())
}
fn count() -> u64 {
    crate::map::hash::count(&unsafe { map_slab(FD) }.expect("ok"))
}
fn encode(k: u32, phase: u32) -> u64 {
    let (hi, lo) = if phase == 0 {
        (0x0bad0000, k)
    } else {
        (0xf00d0000, k ^ 0x9e3779b9)
    };
    ((hi | (k & 0xffff) as u64) << 32) | lo as u64
}

fixture!(in_shm, fixed_capacity_flags_and_large_keys, || unsafe {
    let n = (10usize.saturating_add(1).next_power_of_two()) as u64;
    assert!(n > 10);
    create(FD, attr(HASH, 4, 8, 10));
    let k = (0..).find(|&k| hash(k) % n == n - 1).expect("find");
    assert_put_any(FD, &k, &0x123456789abcdef0u64, false);
    let mut first = 0u32;
    assert_eq!(next_key(FD, null(), out(&mut first)), 0);
    assert_eq!(first, k);
    create(1, attr(HASH, 4, 8, 1));
    assert_put_any(1, &1, &11u64, false);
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
        let suffixes = (0..=16u32).map(|i| (i, round * 16 + u64::from(i)));
        for (i, suffix) in suffixes.clone() {
            key[511] = suffix;
            let expected = if i == 16 { -E2BIG } else { 0 };
            assert_eq!(put(2, &key, &i, NOEXIST, false), expected);
        }
        for (i, suffix) in suffixes.take(16) {
            key[511] = suffix;
            assert_eq!(read::<u32>(lookup(2, &key, false)), i);
            assert_eq!(delete(2, &key, false), 0);
        }
        assert_eq!(next_key(2, null(), out(&mut key)), -ENOENT as i32);
    }
});

fixture!(in_shm, striped_publication_erase_and_refill, || unsafe {
    create(FD, attr(HASH, 4, 8, 64));
    let observations = AtomicU32::new(0);
    let get = |k: u32| lookup(FD, &k, false);
    let reader = |i| {
        for j in 0..48 {
            let k = (j + i * 13) % 48;
            let p = get(k);
            if !p.is_null() {
                let v = read::<u64>(p);
                assert!(v == encode(k, 0) || v == encode(k, 1));
                observations.fetch_add(1, Relaxed);
            }
        }
    };
    let write = |w, round| {
        for k in w * 12..w * 12 + 12 {
            retry_busy(|| put(FD, &k, &encode(k, round & 1), ANY, true));
        }
    };
    race(4, reader, || parallel_rounds(4, 200, write));
    assert!(observations.load(Relaxed) > 0);
    assert_eq!(count(), 48);
    for k in 0..48 {
        assert_eq!(read::<u64>(get(k)), encode(k, 1));
    }
    // Distinct keys can share a nonblocking writer stripe.
    let erase = |w, i| retry_busy(|| delete(FD, &(w + i * 4), false));
    parallel_rounds(4, 12, erase);
    assert_eq!(count(), 0);
    for k in 0..48 {
        assert!(get(k).is_null());
    }
    for k in 0..48 {
        assert_put_any(FD, &k, &encode(k, 1), true);
    }
    assert_eq!(count(), 48);
});

fixture!(
    in_shm,
    nonblocking_stripe_keeps_a_successful_writers_last_value,
    || unsafe {
        create(FD, attr(HASH, 8, 8, 1));
        let update = |v: u64| put(FD, &1u64, &v, ANY, false);
        let rc = with_map_lock(FD, 0, |lock| {
            let _held = lock.take().expect("lock");
            update(0)
        });
        assert_eq!(rc, Some(-EBUSY));
        assert_eq!(count(), 0);
        let last = [const { AtomicU64::new(0) }; 2];
        parallel_rounds(2, 2000, |w, i| {
            let v = encode(i, w);
            match update(v) {
                0 => last[w as usize].store(v, Relaxed),
                rc => assert_eq!(rc, -EBUSY),
            }
        });
        assert_eq!(count(), 1);
        let v = read::<u64>(lookup(FD, &1u64, false));
        assert_ne!(v, 0);
        assert!(last.iter().any(|x| x.load(Relaxed) == v));
    }
);

fixture!(
    in_shm,
    killed_writers_preserve_chains_values_and_capacity,
    || unsafe {
        let size = getpagesize() as u32 * 2;
        let value = vec![0x5au8; size as usize];
        let insert = |k: u32| assert_put_any(FD, &k, &value[..], false);
        create(FD, attr(LRU_HASH, 4, size, 1));
        insert(0);
        fault(ptr(&1), false);
        assert!(!lookup(FD, &0, false).is_null());
        insert(1);
        bpftime_close(FD);
        each_map([HASH, LRU_HASH].map(|ty| attr(ty, 4, size, 65)), |_| {
            let mut collisions = (0..).filter(|&k| hash(k).is_multiple_of(128));
            let first = collisions.next().expect("item");
            let second = collisions.next().expect("item");
            insert(first);
            insert(second);
            fault(ptr(&first), false);
            let saved = lookup(FD, &first, false);
            assert!(!saved.is_null());
            assert_eq!(core::slice::from_raw_parts(saved, value.len()), value);
            fault(ptr(&first), true);
            for _ in 0..66 {
                fault(ptr(&collisions.next().expect("item")), false);
            }
            assert_eq!(count(), 2);
            assert_eq!(keys(FD, 2).len(), 2);
            for k in (0..).filter(|&k| !hash(k).is_multiple_of(64)).take(63) {
                insert(k);
            }
            assert_eq!(count(), 65);
            assert_eq!(delete(FD, &first, false), 0);
            assert_eq!(read::<u64>(lookup(FD, &second, false)), 0x5a5a5a5a5a5a5a5a);
            insert(first);
            assert_eq!(count(), 65);
        });
    }
);

fixture!(in_shm, clock_eviction_and_hot_key_survival, || unsafe {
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

fixture!(
    in_shm,
    clock_eviction_under_concurrent_touches_and_busy_victim_stripes,
    || unsafe {
        each_map([1, 2].map(|cap| attr(LRU_HASH, 4, 8, cap)), |map| {
            let cap = map.max_ents;
            let last = AtomicU32::new(cap - 1);
            let insert = |k: u32| assert_put_any(FD, &k, &1u64, false);
            for k in 0..cap {
                insert(k)
            }
            let touch = |_| {
                let k = last.load(Relaxed);
                for d in 0..cap {
                    lookup(FD, &(k - d), false);
                }
            };
            race(1, touch, || {
                for k in cap..cap + 200_000 {
                    insert(k);
                    last.store(k, Relaxed)
                }
            });
        });
        create(FD, attr(LRU_HASH, 4, 65536, 64));
        let value = vec![0x5au8; 65536];
        let update = |k: u32, f, sys| put(FD, &k, &value[..], f, sys);
        let seed = |k| assert_eq!(update(k, ANY, true), 0);
        let victims = (0..).filter(|&k| hash(k) & 63 == 0).take(63);
        let writer = victims.clone().next().expect("write");
        let last = victims.inspect(|&k| seed(k)).last().expect("item");
        let mut stream = (last + 1..).filter(|&k| hash(k) & 63 == 1);
        seed(stream.next().expect("item"));
        let started = AtomicBool::new(false);
        let contend = |_| {
            update(writer, EXIST, true);
            started.store(true, Relaxed)
        };
        race(1, contend, || {
            while !started.load(Relaxed) {
                thread::yield_now()
            }
            for k in stream.take(1000) {
                let rc = update(k, ANY, false);
                assert!(rc == 0 || rc == -EBUSY);
            }
        });
    }
);

fixture!(
    in_shm,
    per_cpu_lru_preserves_slices_and_reuses_storage,
    || unsafe {
        create(FD, attr(LRU_PERCPU_HASH, 4, 3, 2));
        let n = map_value_size(FD).expect("ok") as usize / 8;
        assert!(n > 0);
        let buf = vec![u64::MAX; n];
        let update = |k: u32, f| put(FD, &k, &buf[..], f, true);
        assert_eq!(update(1, NOEXIST), 0);
        assert_eq!(update(2, ANY), 0);
        let saved = override_vcpu(n as i32 - 1);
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
        restore_vcpu(saved);
        let mut values = buf.clone();
        assert_eq!(take(&1, &mut values[..]), 0);
        assert_eq!(values[cpu].to_ne_bytes(), [4, 5, 6, 0, 0, 0, 0, 0]);
        let base = bpftime_map_storage(FD);
        for k in 4..2000 {
            assert_eq!(update(k, ANY), 0)
        }
        assert_eq!(bpftime_map_storage(FD), base);
    }
);
