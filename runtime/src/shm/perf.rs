// SPDX-License-Identifier: MIT
//! Shared perf event state and sample admission.
#![forbid(unsafe_code)]
use super::ring::Ring;
use crate::{
    map::perf,
    sys::{E2BIG, EBUSY, ECANCELED},
};
/// Include the raw prefix and alignment slack in the 16-bit perf header size.
pub fn record_size<T>(payload: usize) -> Option<u16> {
    u16::try_from(Ring::record_size(size_of::<T>(), payload)?).ok()
}

pub fn admit(size: usize, capacity: usize) -> i32 {
    let len = record_size::<perf::PerfSampleRaw>(size);
    return_if!(len.is_none(), -E2BIG as i32);
    i32::from(capacity != 0)
}
pub fn finish(idx: i32, rc: i32, release: impl FnOnce(i32)) -> i32 {
    // After installation, reset owns the spill cell and may already
    // have handed it to another event. Only undo a private reservation.
    return_if!(rc == -ECANCELED, -EBUSY as i32);
    if rc < 0 && idx >= 0 {
        release(idx);
    }
    rc
}
#[test]
fn spill_cleanup_depends_on_ownership_transfer() {
    for (status, expected, cleanup) in [
        (-ECANCELED, -EBUSY as i32, false),
        (-EBUSY as i32, -EBUSY as i32, true),
    ] {
        let mut released = false;
        let rc = finish(3, status, |idx| {
            assert_eq!(idx, 3);
            released = true;
        });
        assert_eq!((rc, released), (expected, cleanup));
    }
}
