use inline_hook_core::{aarch64 as a, x86 as x, Error};
#[test]
fn x86_lengths() {
    for (b, n) in [
        (&[0xf3, 0x0f, 0x1e, 0xfa][..], 4),
        (&[0x48, 0x8b, 0x05, 0, 0, 0, 0], 7),
        (&[0xc5, 0xf8, 0x77], 3),
        (&[0xc4, 0xe2, 0x7d, 0x58, 0x44, 0x24, 0x08], 7),
        (&[0x62, 0xf1, 0x7c, 0x48, 0x58, 0xc1], 6),
        (&[0x62, 0xe2, 0x7d, 0x48, 0x7a, 0xc6], 6),
        (&[0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0], 10),
        (&[0x66, 0x81, 0xec, 1, 0], 5),
    ] {
        assert_eq!(x::decode(b).unwrap().len, n, "{b:x?}");
        for len in 0..n {
            assert!(x::decode(&b[..len]).is_err());
        }
    }
    assert!(x::decode(&[0x90; 16]).is_ok());
    assert!(x::decode(&[0x66; 16]).is_err());
    assert!(x::decode(&[0xc7, 0xf8, 0, 0, 0, 0]).is_err());
    assert!(x::decode(&[0xe2, 0]).is_err());
}
#[test]
fn x86_relocation_and_validation() {
    for bytes in [
        &[0x48, 0x8b, 0x05, 0x78, 0x56, 0, 0][..],
        &[0xe8, 0, 1, 0, 0],
        &[0xeb, 0x7f],
        &[0x75, 0x7f],
        &[0x0f, 0x85, 0, 1, 0, 0],
        &[0x75, 0, 0x90, 0x90, 0x90],
    ] {
        let n = if bytes[0] == 0x75 && bytes.len() == 5 {
            5
        } else {
            1
        };
        let mut b = x::relocate(bytes, 0x10000, 0x20000, n).unwrap();
        x::validate(bytes, 0x10000, 0x20000, &b).unwrap();
        b.bytes[1] ^= 1;
        assert!(x::validate(bytes, 0x10000, 0x20000, &b).is_err());
    }
    assert!(x::relocate(&[0x75, 0xff, 0x90, 0x90, 0x90], 0x10000, 0x20000, 5).is_err());
    assert_eq!(
        x::relocate(&[0xc3], 0, 100, 5).err(),
        Some(Error::Unsupported)
    );
    assert!(x::relocate(&[0xe8, 0, 0, 0, 0], 0, 1 << 40, 5).is_err());
}
#[test]
fn arm_classes() {
    for i in [
        0x14000020, 0x94000020, 0x54000401, 0xb4000401, 0xb5000401, 0x36000401, 0x37000401,
        0x10000401, 0x90000401, 0x58000401, 0x1c000401, 0xd503245f, 0xd503233f,
    ] {
        let new = a::relocate(i, 0x100000, 0x101000).unwrap();
        a::validate(i, new, 0x100000, 0x101000).unwrap();
        assert!(a::validate(i, new ^ 1, 0x100000, 0x101000).is_err());
    }
    assert!(a::relocate(0x36000401, 0, 1 << 20).is_err());
    assert!(a::relocate(0x14000020, 1, 4).is_err());
}
#[test]
fn arm_boundaries() {
    for (i, bits, scale) in [
        (0x14000000, 26, 2),
        (0x54000000, 19, 2),
        (0x34000000, 19, 2),
        (0x36000000, 14, 2),
        (0x18000000, 19, 2),
        (0x10000000, 21, 0),
        (0x90000000, 21, 12),
    ] {
        let origin = 0x10_0000_0000;
        for d in [-(1i64 << (bits - 1)), -1, 0, 1, (1i64 << (bits - 1)) - 1] {
            let d = if scale == 0 { d & !3 } else { d };
            let dest = (origin as i64 - (d << scale)) as u64;
            let new = a::relocate(i, origin, dest).unwrap();
            a::validate(i, new, origin, dest).unwrap();
        }
    }
}

#[test]
fn sixteen_byte_probes() {
    use inline_hook_core::patch;
    for landing in [false, true] {
        let off = if landing { 4 } else { 0 };
        let mut code = [0xcc; 32];
        code[..16].fill(0x90);
        let mut words = [0xd503201f; 3];
        if landing {
            code[..4].copy_from_slice(&[0xf3, 15, 30, 250]);
            words[0] = 0xd50324df;
        }
        for base in [0x10000, 0x30000] {
            let mut body = [0; 384];
            let p = patch::intel(&code, &[], 0x20000, false, base, &mut body).unwrap();
            assert_eq!((p.at, p.len), (0x20000 + off, 5));
            assert_eq!((p.at + 5).wrapping_add_signed(p.word as i32 as isize), base);
            assert_eq!(&body[4..9], &[0x90; 5]);
            let jump = x::decode(&body[9..]).unwrap();
            assert_eq!(
                x::target(&body[9..], base as u64 + 137, jump).unwrap(),
                (p.at + 5) as u64
            );
            let p = patch::arm64(words, 0x20000, true, base, &mut body).unwrap();
            assert_eq!((p.at, p.len), (0x20000 + off, 4));
            assert_eq!(a::target(p.word, p.at as u64), Some(base as u64));
            let back = u32::from_le_bytes(body[4..8].try_into().unwrap());
            assert_eq!(a::target(back, base as u64 + 132), Some((p.at + 4) as u64));
        }
    }
}
