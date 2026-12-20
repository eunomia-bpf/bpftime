//! Bounded verification harnesses; excluded from production builds.
use crate::*;
#[kani::proof]
#[kani::unwind(18)]
fn decoder_bounds() {
    let b: [u8; 16] = kani::any();
    if let Ok(i) = x86::decode(&b) {
        assert!(i.len > 0 && i.len <= 15);
    }
}
#[kani::proof]
fn displacement_invariant() {
    let a: u64 = kani::any();
    let b: u64 = kani::any();
    if let Ok(d) = delta(a, b, 32) {
        assert_eq!(b.wrapping_add_signed(d), a);
    }
}
#[kani::proof]
fn lifecycle_retention() {
    let active: usize = kani::any();
    let q: bool = kani::any();
    let r = lifecycle::transition(
        lifecycle::State::Disabled,
        lifecycle::Event::Reclaim {
            quiescent: q,
            active,
        },
    );
    assert_eq!(r.is_ok(), q && active == 0);
}
#[kani::proof]
#[kani::unwind(66)]
fn return_reservation() {
    use core::sync::atomic::{AtomicUsize, Ordering};
    let n: usize = kani::any();
    kani::assume(n <= return_stack::CAPACITY);
    let d = AtomicUsize::new(n);
    if return_stack::reserve(&d).is_some() {
        return_stack::release(&d);
    }
    assert_eq!(d.load(Ordering::Relaxed), n);
}
#[kani::proof]
#[kani::unwind(34)]
fn elf_bounds() {
    let b: [u8; 32] = kani::any();
    let s = [elf::Segment {
        address: 0,
        bytes: &b,
    }];
    let i = elf::Image {
        base: 0,
        machine: 62,
        segments: &s,
    };
    let _ = i.find(&b, b"x");
}
