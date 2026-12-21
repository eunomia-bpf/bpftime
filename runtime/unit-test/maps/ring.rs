// SPDX-License-Identifier: MIT
use super::*;
use crate::map::ringbuf::HEADER;
use core::ptr::NonNull;

fn ring() -> *const crate::shm::lock::ShmLock {
    create(FD, attr(RINGBUF, 0, 0, get_page()));
    let lock = unsafe { bpftime_map_lock(FD, 0) };
    assert!(!lock.is_null());
    lock
}
fn get_page() -> u32 {
    unsafe { getpagesize() as u32 }
}
// A successful reservation owns one contiguous payload until submit/discard.
// Keep the length with the pointer and consume the reservation on publication.
struct Reservation {
    data: NonNull<u8>,
    len: usize,
}
impl Reservation {
    // SAFETY: data is a fresh reservation of len bytes in the live FD ring.
    unsafe fn new(data: NonNull<u8>, len: usize) -> Self {
        let page = get_page() as usize;
        let producer = bpftime_get_ringbuf_producer_page(FD);
        assert!(!producer.is_null());
        let base = producer.add(page);
        let offset = data.addr().get().saturating_sub(base.addr());
        assert!(offset >= HEADER && offset.is_multiple_of(8));
        assert!(offset <= page && len <= page - offset);
        assert_eq!(read::<i32>(base.add(offset - size_of::<i32>())), FD);
        Self { data, len }
    }

    fn submit(self, bytes: &[u8]) {
        assert_eq!(bytes.len(), self.len);
        unsafe {
            atomic_store_bytes(self.data.as_ptr(), bytes.as_ptr(), self.len);
            bpftime_ringbuf_submit(FD, self.data.as_ptr(), 0);
        }
    }

    fn discard(self) {
        unsafe { bpftime_ringbuf_submit(FD, self.data.as_ptr(), 1) }
    }
}
fn reserve(len: usize) -> Reservation {
    unsafe {
        let data = NonNull::new(bpftime_ringbuf_reserve(FD, len as u64))
            .unwrap_or_else(|| panic!("failed to reserve {len} bytes"));
        Reservation::new(data, len)
    }
}
fn poll() -> Vec<Vec<u8>> {
    extern "C" fn collect(ctx: *mut c_void, data: *mut c_void, len: usize) -> i32 {
        unsafe {
            (*ctx.cast::<Vec<Vec<u8>>>())
                .push(core::slice::from_raw_parts(data.cast(), len).to_vec())
        }
        0
    }
    let mut records = Vec::new();
    let n = unsafe { bpftime_poll_from_ringbuf(FD, out(&mut records).cast(), Some(collect)) };
    assert_eq!(n, records.len() as i32);
    records
}
#[test]
fn last_header_wrap_discard_and_busy_order() {
    in_shm(|| unsafe {
        ring();
        for size in [1 << 30, 1 << 31] {
            let mut err = 0;
            assert!(bpftime_ring_reserve(FD, size, &mut err).is_null());
            assert_eq!(err, -E2BIG as i32);
        }
        let n = get_page() as usize - HEADER;
        assert_eq!(n % 56, 0);
        for _ in 0..n / 56 {
            reserve(48).submit(&[0x11; 48])
        }
        assert_eq!(poll().len(), n / 56);
        for v in [0xab, 0xcd] {
            reserve(16).submit(&[v; 16])
        }
        assert_eq!(poll(), [vec![0xab; 16], vec![0xcd; 16]]);
        let [a, discard, pending, behind] = [16, 24, 16, 12].map(reserve);
        a.submit(&[0x11; 16]);
        discard.discard();
        behind.submit(&[0x33; 12]);
        assert_eq!(poll(), [vec![0x11; 16]]);
        assert!(poll().is_empty());
        pending.submit(&[0x22; 16]);
        assert_eq!(poll(), [vec![0x22; 16], vec![0x33; 12]]);
        assert!(!bpftime_ready(FD));
    });
}
fn submit_pair(slot: Reservation, id: u64, seq: u64) {
    let mut bytes = vec![0; slot.len];
    bytes[..8].copy_from_slice(&id.to_ne_bytes());
    bytes[8..16].copy_from_slice(&seq.to_ne_bytes());
    slot.submit(&bytes);
}
fn produce(id: u64, seq: u64) {
    let size = [16, 24, 48, 100, 200][((id + seq) % 5) as usize];
    let deadline = Instant::now() + Duration::from_secs(90);
    loop {
        let mut err = 0;
        let p = unsafe { bpftime_ring_reserve(FD, size, &mut err) };
        if let Some(data) = NonNull::new(p) {
            submit_pair(unsafe { Reservation::new(data, size as usize) }, id, seq);
            break;
        }
        assert!(err == -EBUSY as i32 || err == -ENOSPC as i32);
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
}
fn drain(n: usize) -> Vec<[u64; 2]> {
    let deadline = Instant::now() + Duration::from_secs(90);
    let mut got = Vec::new();
    while got.len() < n {
        for record in poll() {
            assert!(record.len() >= 16);
            let (words, _) = record.as_chunks::<8>();
            got.push([u64::from_ne_bytes(words[0]), u64::from_ne_bytes(words[1])]);
        }
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    got.sort_unstable();
    got
}
#[test]
fn concurrent_reserves_with_spare_capacity() {
    in_shm(|| unsafe {
        // All 80,000 records fit even without a consumer.
        create(FD, attr(RINGBUF, 0, 0, 2 << 20));
        let before = bpftime_shm_lock_trylock_skips();
        parallel(8, |_| {
            for _ in 0..10_000 {
                let mut err = 0;
                let p = bpftime_ring_reserve(FD, 8, &mut err);
                if p.is_null() {
                    assert_eq!(err, -EBUSY as i32);
                } else {
                    bpftime_ringbuf_submit(FD, p, 1);
                }
            }
        });
        let drops = bpftime_shm_lock_trylock_skips() - before;
        assert!(drops < 800, "{drops} missed reservations");
    });
}

#[test]
fn live_holder_and_killed_holder() {
    in_shm(|| unsafe {
        let lock = ring();
        assert_eq!(bpftime_shm_lock_acquire(lock, true), 0);
        assert!(preserves_errno(|| bpftime_ringbuf_reserve(FD, 32)).is_null());
        thread::scope(|s| {
            let (tx, rx) = std::sync::mpsc::channel();
            s.spawn(move || {
                let mut err = 0;
                let start = Instant::now();
                assert!(preserves_errno(|| bpftime_ring_reserve(FD, 32, &mut err)).is_null());
                let elapsed = start.elapsed();
                assert_eq!(err, -EBUSY as i32);
                assert!(elapsed < Duration::from_millis(1), "{elapsed:?}");
                let _ = tx.send(());
            });
            // Release even if a regression blocks the waiter.
            let result = rx.recv_timeout(Duration::from_secs(2));
            bpftime_shm_lock_release(lock);
            assert!(result.is_ok());
        });
        reserve(32).discard();
        wait(
            child(|| {
                assert_eq!(bpftime_shm_lock_acquire(lock, true), 0);
                raise(9);
            }),
            9,
        );
        submit_pair(reserve(16), 0, 1);
        for seq in 2..20 {
            produce(0, seq)
        }
        assert!(drain(19).into_iter().eq((1..20).map(|i| [0, i])));
    });
}
#[test]
fn multiple_laps_across_processes_and_threads() {
    in_shm(|| unsafe {
        ring();
        let children = [4, 5, 6, 7].map(|id| {
            child(|| {
                bpftime_initialize_global_shm(1);
                assert_ne!(bpftime_is_ringbuf_map(FD), 0);
                for i in 0..400 {
                    produce(id, i)
                }
            })
        });
        let got = thread::scope(|s| {
            for id in 0..4 {
                s.spawn(move || {
                    for i in 0..1200 {
                        produce(id, i)
                    }
                });
            }
            drain(6400)
        });
        for pid in children {
            wait(pid, 0)
        }
        let expected =
            (0..8).flat_map(|id| (0..if id < 4 { 1200 } else { 400 }).map(move |i| [id, i]));
        assert!(got.into_iter().eq(expected));
    });
}
