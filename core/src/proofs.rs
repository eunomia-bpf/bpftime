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
    use lifecycle::{transition, Event::*, State::*};
    let raw: usize = kani::any();
    let Ok(s) = lifecycle::decode(raw) else {
        assert!(raw > 3);
        return;
    };
    assert_eq!(s as usize, raw);
    let active = kani::any();
    let quiescent = kani::any();
    let r = transition(s, Reclaim { quiescent, active });
    if s == Disabled && quiescent && active == 0 {
        assert_eq!(r, Ok(Reclaimed));
    } else {
        assert!(r.is_err());
    }
    let live = matches!(s, Enabled | Disabled);
    assert_eq!(
        transition(s, Publish),
        (s == Prepared).then_some(Enabled).ok_or(Error::Invalid)
    );
    assert_eq!(
        transition(s, Disable),
        live.then_some(Disabled).ok_or(Error::Invalid)
    );
    assert_eq!(
        transition(s, Enable),
        live.then_some(Enabled).ok_or(Error::Invalid)
    );
}

#[kani::proof]
fn return_reservation() {
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let n: usize = kani::any();
    kani::assume(n <= 64);
    let d = AtomicUsize::new(n);
    let index = return_stack::reserve(&d);
    if n == 64 {
        assert!(index.is_none());
    } else {
        assert_eq!(index, Some(n));
        assert_eq!(d.load(Relaxed), n + 1);
        assert!(d.load(Relaxed) <= 64);
        return_stack::release(&d);
    }
    assert_eq!(d.load(Relaxed), n);
}

#[kani::proof]
#[kani::unwind(5)]
fn landing_pads() {
    let words: [u32; 3] = kani::any();
    if let Ok((n, signed)) = aarch64::landing(words) {
        assert!(n < 3);
        let mut count = 0;
        for w in &words[..n] {
            if *w == 0xd503233f {
                count += 1;
            } else {
                assert_eq!(*w & !0xc0, 0xd503241f);
            }
        }
        assert_eq!(count, signed as i32);
        assert_ne!(words[n] & !0xc0, 0xd503241f);
        assert_ne!(words[n], 0xd503233f);
    }
    assert_eq!(
        aarch64::landing([0xd503245f, 0xd503233f, 0xd503201f]),
        Ok((2, true))
    );
}

#[kani::proof]
fn arm_relocation() {
    let (word, pc, dst): (u32, u64, u64) = kani::any();
    let spec = if word & 0x7c000000 == 0x14000000 {
        (26, 2, 0x03ffffff)
    } else if word & 0xff000000 == 0x54000000
        || word & 0x7e000000 == 0x34000000
        || word & 0x3b000000 == 0x18000000
    {
        (19, 2, 0x00ffffe0)
    } else if word & 0x7e000000 == 0x36000000 {
        (14, 2, 0x0007ffe0)
    } else if word & 0x1f000000 == 0x10000000 {
        (21, if word >> 31 == 1 { 12 } else { 0 }, 0x60ffffe0)
    } else {
        return;
    };
    let (bits, scale, mask) = spec;
    let target = aarch64::target(word, pc).unwrap();
    let d = (target >> scale) as i128 - (dst >> scale) as i128;
    let limit = 1i128 << (bits - 1);
    let r = aarch64::relocate(word, pc, dst);
    assert_eq!(r.is_ok(), (pc | dst) & 3 == 0 && d >= -limit && d < limit);
    if let Ok(z) = r {
        assert_eq!(word & !mask, z & !mask);
        assert_eq!(aarch64::target(z, dst), Some(target));
        assert!(aarch64::validate(word, z, pc, dst).is_ok());
        let bit = kani::any::<u32>() % 32;
        assert!(aarch64::validate(word, z ^ (1 << bit), pc, dst).is_err());
    }
}

#[kani::proof]
#[kani::unwind(7)]
fn hotpatch_entry() {
    let padding: [u8; 5] = kani::any();
    let entry: [u8; 2] = kani::any();
    let pc: u64 = kani::any();
    let valid =
        padding.iter().all(|b| *b == 144 || *b == 204) && pc % 2 == 0 && entry == [102, 144];
    assert_eq!(hotpatch::validate(&padding, &entry, pc).is_ok(), valid);
    assert!(hotpatch::validate(&padding[..4], &entry, pc).is_err());
    let j = hotpatch::JUMP.to_le_bytes();
    let i = x86::decode(&j).unwrap();
    assert_eq!(i.relative, x86::Relative::Jump);
    assert_eq!(x86::target(&j, pc, i), Ok(pc.wrapping_sub(5)));
}

fn check_x86(src: &[u8], length: usize, expected: u64) {
    let dst: u64 = kani::any();
    let result = x86::relocate(src, 0x1_0000_0000, dst, 1);
    let next = dst.wrapping_add(length as u64);
    assert_eq!(result.is_ok(), delta(expected, next, 32).is_ok());
    if let Ok(b) = result {
        assert_eq!(b.len, length);
        assert_eq!(b.consumed, src.len());
        let d = i32::from_le_bytes(b.bytes[length - 4..length].try_into().unwrap());
        assert_eq!(next.wrapping_add_signed(d as i64), expected);
    }
}

macro_rules! relative {
    ($name:ident, [$($op:expr),+]) => {
        #[kani::proof]
        #[kani::unwind(1)]
        fn $name() {
            let d = kani::any::<i32>();
            let [a,b,c,e]=d.to_le_bytes();
            let src = [$($op,)+ a,b,c,e];
            let t = (0x1_0000_0000u64 + src.len() as u64).wrapping_add_signed(d as i64);
            kani::assume(t < 0x1_0000_0000 || t >= 0x1_0000_0000 + src.len() as u64);
            check_x86(&src,src.len(),t);
        }
    };
}
relative!(rip_load, [0x48, 0x8b, 5]);
relative!(near_call, [0xe8]);
relative!(near_jump, [0xe9]);
relative!(near_condition, [0x0f, 0x80 | (kani::any::<u8>() & 15)]);

#[kani::proof]
#[kani::unwind(1)]
fn short_expansion() {
    let d = kani::any::<i8>();
    kani::assume(d < -2 || d >= 0);
    let t = 0x1_0000_0002u64.wrapping_add_signed(d as i64);
    check_x86(&[0xeb, d as u8], 5, t);
}
#[kani::proof]
#[kani::unwind(1)]
fn short_condition() {
    let d = kani::any::<i8>();
    kani::assume(d < -2 || d >= 0);
    let t = 0x1_0000_0002u64.wrapping_add_signed(d as i64);
    check_x86(&[0x75, d as u8], 6, t);
}

#[kani::proof]
#[kani::unwind(1)]
fn validator_call() {
    let src = [0xe8, 10, 0, 0, 0];
    let (dst, d): (u64, i32) = kani::any();
    let mut block = x86::Block {
        bytes: [0; 256],
        len: 5,
        consumed: 5,
    };
    block.bytes[0] = 0xe8;
    block.bytes[1..5].copy_from_slice(&d.to_le_bytes());
    block.len = (kani::any::<u8>() % 6) as usize;
    let accepted = validator::x86(&src, 100, dst, &block).is_ok();
    assert_eq!(
        accepted,
        block.len == 5 && dst as i128 + 5 + d as i128 == 115
    );
}

#[kani::proof]
#[kani::unwind(2)]
fn validator_boundaries() {
    // A backward Jcc to itself can be remapped. A jump one byte later would
    // enter its own immediate and has no corresponding output boundary.
    let off = kani::any::<u8>() | 0xfe;
    let src = [0x75, off];
    let mut b = x86::Block {
        bytes: [0; 256],
        len: kani::any(),
        consumed: 2,
    };
    let d: i32 = kani::any();
    b.bytes[..2].copy_from_slice(&[0x0f, 0x85]);
    b.bytes[2..6].copy_from_slice(&d.to_le_bytes());
    assert_eq!(
        validator::x86(&src, 100, 500, &b).is_ok(),
        off == 0xfe && b.len == 6 && d == -6
    );
}

#[kani::proof]
#[kani::unwind(3)]
fn elf_bounds() {
    let bytes: [u8; 64] = kani::any();
    let _ = elf::headers(&bytes);
    let address: u64 = kani::any();
    let segments = [elf::Segment {
        address,
        bytes: &bytes,
    }];
    let image = elf::Image {
        base: kani::any(),
        machine: 62,
        segments: &segments,
    };
    let (at, len): (u64, usize) = kani::any();
    if let Ok(slice) = image.read(at, len) {
        assert!(at >= address && at - address <= 64);
        assert_eq!(slice.len(), len);
        assert!(len <= 64 - (at - address) as usize);
    }
    // Two records cannot contain all five required tags plus DT_NULL.
    assert!(image.find(&bytes[..32], b"x").is_err());
}

#[kani::proof]
#[kani::unwind(7)]
fn elf_relocations() {
    // One record in each table, unrestricted symbol, name and slot offsets.
    let (index, offset, slot, size): (u32, u32, u64, u64) = kani::any();
    let mut sym = [0; 24];
    sym[..4].copy_from_slice(&offset.to_le_bytes());
    let mut relocation = [0; 24];
    relocation[..8].copy_from_slice(&slot.to_le_bytes());
    let arm: bool = kani::any();
    let kind: u32 = if arm { 1026 } else { 7 };
    relocation[8..12].copy_from_slice(&kind.to_le_bytes());
    relocation[12..16].copy_from_slice(&index.to_le_bytes());
    let segments = [
        elf::Segment {
            address: 64,
            bytes: &sym,
        },
        elf::Segment {
            address: 96,
            bytes: b"x\0",
        },
        elf::Segment {
            address: 128,
            bytes: &relocation,
        },
    ];
    let image = elf::Image {
        base: 0,
        machine: if arm { 183 } else { 62 },
        segments: &segments,
    };
    let mut dynamic = [0u8; 96];
    let plt: bool = kani::any();
    dynamic[0] = 6;
    dynamic[8] = 64;
    dynamic[16] = 5;
    dynamic[24] = 96;
    dynamic[32] = 10;
    dynamic[40] = 2;
    dynamic[48] = if plt { 23 } else { 7 };
    dynamic[56] = 128;
    dynamic[64] = if plt { 2 } else { 8 };
    dynamic[72..80].copy_from_slice(&size.to_le_bytes());
    let result = image.find(&dynamic, b"x");
    if index == 0 && offset == 0 && slot & 7 == 0 && size == 24 {
        assert_eq!(result, Ok(slot));
    } else {
        assert!(result.is_err());
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn x86_thunk() {
    let (pc, site, dispatch, target) = kani::any();
    let b = thunk::build(62, pc, site, dispatch, target).unwrap();
    assert_eq!(&b[16..24], &site.to_le_bytes());
    assert_eq!(&b[30..38], &dispatch.to_le_bytes());
    let i = x86::decode(&b[24..30]).unwrap();
    assert_eq!(
        x86::target(&b[24..30], pc.wrapping_add(24), i),
        Ok(pc.wrapping_add(30))
    );
}

#[kani::proof]
#[kani::unwind(10)]
fn arm_thunk() {
    let (pc, site, dispatch, target) = kani::any();
    let b = thunk::build(183, pc, site, dispatch, target);
    let jump_pc = pc.wrapping_add(76);
    assert_eq!(
        b.is_ok(),
        (pc | target) & 3 == 0 && delta(target, jump_pc, 28).is_ok()
    );
    if let Ok(b) = b {
        assert_eq!(&b[32..40], &site.to_le_bytes());
        assert_eq!(&b[40..48], &dispatch.to_le_bytes());
        for (at, to) in [
            (16, pc.wrapping_add(32)),
            (20, pc.wrapping_add(40)),
            (76, target),
        ] {
            let w = u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
            assert_eq!(aarch64::target(w, pc.wrapping_add(at as u64)), Some(to));
        }
        assert!(thunk::validate(183, pc, site, dispatch, target, &b[..79]).is_err());
    }
}

#[kani::proof]
#[kani::unwind(65)]
fn registry_reuse() {
    let mut r = registry::INITIAL;
    let (target, got): (usize, usize) = kani::any();
    kani::assume(target != 0);
    let id = r.reserve(8, target, got).unwrap();
    assert_eq!(r.reserve(16, target, got), Err(Error::Duplicate));
    assert_eq!(r.take(id), Ok(8));
    assert!(r.take(id).is_err());
    let newer = r.reserve(8, target, got).unwrap();
    assert!(newer > id && r.take(id).is_err());
    assert_eq!(r.take(newer), Ok(8));
}
#[kani::proof]
fn reservation_limit() {
    let (i, e): (usize, usize) = kani::any();
    let r = registry::ticket(i, e);
    assert_eq!(r.is_ok(), i < 64 && e < usize::MAX);
    if let Ok(id) = r {
        assert!(id > e)
    }
}
#[kani::proof]
fn trampoline_slots() {
    let (page, i, j) = kani::any();
    if let Ok((a, b)) = layout::slot(page, i) {
        assert!(a < b && b <= page && i < 2);
        if let Ok((c, d)) = layout::slot(page, j) {
            assert!(i == j || b <= c || d <= a)
        }
    }
}
#[kani::proof]
fn branch_range() {
    let (pc, to, arm): (u64, u64, bool) = kani::any();
    let d = to as i128 - pc as i128;
    let ok = if arm {
        (pc | to) & 3 == 0 && (-33554432..33554432).contains(&(d / 4))
    } else {
        pc.checked_add(5).is_some() && i32::try_from(d - 5).is_ok()
    };
    assert_eq!(layout::reachable(pc, to, arm), ok)
}
#[kani::proof]
fn mapping_window() {
    let (at, n, page) = kani::any();
    if let Ok((base, size)) = layout::pages(at, n, page) {
        assert!(page.is_power_of_two() && page >= 4096 && n > 0);
        assert_eq!((base | size) & (page - 1), 0);
        assert!(base <= at && at + n <= base + size);
        assert!(at - base < page && base + size - (at + n) < page);
    }
}
#[kani::proof]
fn nearest_page() {
    let (lo, hi, pc, page, arm) = kani::any();
    if let Some(a) = layout::hole(lo, hi, pc, page, arm) {
        assert!(a >= lo && a + page <= hi && a >= page);
        assert_eq!(a & (page - 1), 0);
        assert!(layout::reachable(pc as u64, a as u64, arm));
    }
}
#[kani::proof]
fn got_plan() {
    let (base, index, limit, offset, size): (u64, u64, u64, u64, u64) = kani::any();
    let sym = got::symbol(base, index, limit);
    assert_eq!(
        sym.is_ok(),
        index < limit && (base as u128 + index as u128 * 24) <= u64::MAX as u128
    );
    if let Ok(at) = sym {
        assert_eq!(at, base + index * 24)
    }
    if let Ok(p) = got::slot(base, offset) {
        assert_eq!(p, base + offset);
        assert_eq!(p & 7, 0);
        if got::contains(base, size, p) {
            assert!(base <= p && p + 8 <= base + size)
        }
    }
    let (old, new) = kani::any();
    let (a, b) = got::exchange(old, new, false);
    assert_eq!((a, b), (old, new));
    assert_eq!(got::exchange(old, new, true), (b, a));
}
#[kani::proof]
fn backup_window() {
    let (decoded, min, pad) = kani::any();
    if let Ok(n) = patch::length(decoded, min, pad) {
        assert!(min > 0 && min <= decoded && n <= 32 && n == decoded + pad);
        assert!(min == 5 || min == decoded)
    }
}
