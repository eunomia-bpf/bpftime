// SPDX-License-Identifier: MIT
use super::*;
use crate::map::ringbuf::HEADER;
use core::ptr::NonNull;

pub(super) fn ring() {
    create(FD, attr(RINGBUF, 0, 0, get_page()));
}
fn get_page() -> u32 {
    getpagesize() as u32
}
// A successful reservation owns one contiguous payload until submit/discard.
// Keep the length with the pointer and consume the reservation on publication.
pub(super) struct Reservation {
    data: NonNull<u8>,
    len: usize,
}
fn ring_reserve(fd: i32, size: u64) -> Result<Data, i64> {
    ring_view(fd).reserve(fd, size as usize)
}
impl Reservation {
    fn try_reserve(len: usize) -> Result<Self, i64> {
        let ptr = ring_reserve(FD, len as u64)?;
        // SAFETY: data is a fresh reservation of len bytes in the live FD ring.
        let data = NonNull::new(ptr).unwrap_or_else(|| panic!("null reservation"));
        let page = get_page() as usize;
        let ring = ring_view(FD);
        assert!(!ring.head.is_null());
        let offset = data.addr().get().saturating_sub(ring.data.addr());
        assert!(offset >= HEADER && offset.is_multiple_of(8));
        assert!(offset <= page && len <= page - offset);
        let owner = ring.data.wrapping_add(offset - size_of::<i32>());
        assert_eq!(unsafe { read::<i32>(owner) }, FD);
        Ok(Self { data, len })
    }

    pub(super) fn submit(self, bytes: &[u8]) {
        assert_eq!(bytes.len(), self.len);
        unsafe {
            ShmSlice::new(self.data.as_ptr(), self.len).store(bytes);
            bpftime_ringbuf_submit(FD, self.data.as_ptr(), 0);
        }
    }

    fn discard(self) {
        unsafe { bpftime_ringbuf_submit(FD, self.data.as_ptr(), 1) }
    }
}
pub(super) fn reserve(len: usize) -> Reservation {
    Reservation::try_reserve(len).unwrap()
}
pub(super) fn poll() -> Vec<Vec<u8>> {
    type Records = Vec<Vec<u8>>;
    extern "C" fn collect(ctx: Ptr, data: Ptr, len: usize) -> i32 {
        let bytes = unsafe { core::slice::from_raw_parts(data.cast(), len) };
        unsafe { (*ctx.cast::<Records>()).push(bytes.to_vec()) };
        0
    }
    let mut records = Records::new();
    let n = unsafe { bpftime_poll_from_ringbuf(FD, out(&mut records).cast(), Some(collect)) };
    assert_eq!(n, records.len() as i32);
    records
}
fixture!(in_shm, last_header_wrap_discard_and_busy_order, || {
    ring();
    for size in [1 << 30, 1 << 31] {
        assert_eq!(ring_reserve(FD, size), Err(-E2BIG));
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
fn yield_before(deadline: Instant) {
    assert!(Instant::now() < deadline);
    thread::yield_now();
}
fn produce(id: u64, n: u64) {
    for seq in 0..n {
        let size = [16, 24, 48, 100, 200][((id + seq) % 5) as usize];
        let deadline = Instant::now() + Duration::from_secs(90);
        let slot = loop {
            match Reservation::try_reserve(size) {
                Ok(slot) => break slot,
                Err(e) => assert_eq!(e, -ENOSPC),
            }
            yield_before(deadline);
        };
        let mut bytes = vec![0; size];
        bytes[..16].copy_from_slice([id, seq].map(u64::to_ne_bytes).as_flattened());
        slot.submit(&bytes);
    }
}
fn drain(n: usize) -> Vec<[u64; 2]> {
    let deadline = Instant::now() + Duration::from_secs(90);
    let mut got = Vec::new();
    while got.len() < n {
        for record in poll() {
            assert!(record.len() >= 16);
            let words = record.as_chunks::<8>().0;
            got.push([words[0], words[1]].map(u64::from_ne_bytes));
        }
        yield_before(deadline);
    }
    got.sort_unstable();
    got
}
fixture!(in_shm, exit_between_claim_and_busy_header, || unsafe {
    ring();
    run_child(0, || {
        assert_eq!(ring_view(FD).claim(13).map(|(_, slot, _)| slot.end), Ok(24));
    });
    let data = ring_view(FD).data;
    assert_eq!(AtomicU32::from_ptr(data.cast()).load(Relaxed), 0);
    reserve(5).submit(b"later");
    assert!(bpftime_ready(FD));
    assert_eq!(poll(), [b"later".to_vec()]);
    assert!(!bpftime_ready(FD));
});
fixture!(in_shm, nested_reservations_and_real_exhaustion, || unsafe {
    create(FD, attr(RINGBUF, 0, 0, 4096));
    assert!(with_map_lock(FD, 0, |_| ()).is_none());
    kill_on_fault(|| {
        let page = get_page() as usize;
        let data = ring_view(FD).data;
        assert_eq!(mprotect(data, page, 0), 0);
        let _ = ring_reserve(FD, 80);
    });
    run_child(9, || {
        let _pending = reserve(80);
        raise(9);
    });
    assert!(poll().is_empty());
    let first = preserves_errno(|| reserve(80));
    for _ in 1..46 {
        reserve(80).discard();
    }
    assert_eq!(ring_reserve(FD, 80), Err(-ENOSPC));
    assert!(poll().is_empty());
    first.submit(&[42; 80]);
    assert_eq!(poll(), [vec![42; 80]]);
});
fixture!(
    in_shm,
    multiple_laps_across_processes_and_threads,
    || unsafe {
        ring();
        let children = [4, 5, 6, 7].map(|id| {
            child(|| {
                bpftime_initialize_global_shm(1);
                assert_eq!(map_type(FD), RINGBUF);
                produce(id, 400);
            })
        });
        let got = workers(4, |id| produce(id.into(), 1200), || drain(6400));
        for pid in children {
            wait(pid, 0)
        }
        let expected =
            (0..8).flat_map(|id| (0..if id < 4 { 1200 } else { 400 }).map(move |i| [id, i]));
        assert!(got.into_iter().eq(expected));
    }
);
