// Native reference decoding uses host tools and iced-x86 pointer optimizations.
// Miri exercises the safe core through the remaining integration tests.
#![cfg(not(miri))]

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn installed_library_text_against_iced() {
    use iced_x86::{Decoder, DecoderOptions};
    use std::{collections::BTreeSet, process::Command};
    use verihook::engine::x86;
    let output = Command::new("ldconfig").arg("-p").output().unwrap();
    let listing = String::from_utf8(output.stdout).unwrap();
    let mut paths = BTreeSet::new();
    for line in listing.lines() {
        if [
            "libc.so.6",
            "libsqlite3.so.0",
            "libzstd.so.1",
            "libm.so.6",
            "libgcc_s.so.1",
            "libpython3",
            "libz.so.1",
            "libpthread.so.0",
            "libssl.so",
            "libcrypto.so",
        ]
        .iter()
        .any(|x| line.contains(x))
        {
            if let Some(p) = line.split("=> ").nth(1) {
                paths.insert(
                    std::fs::canonicalize(p)
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
    }
    paths.retain(|path| {
        use std::io::Read;
        let mut header = [0; 64];
        std::fs::File::open(path)
            .and_then(|mut f| f.read_exact(&mut header))
            .is_ok()
            && &header[..6] == b"\x7fELF\x02\x01"
            && header[16..20] == [3, 0, 62, 0] // ET_DYN, EM_X86_64
    });
    assert!(paths.len() >= 3);
    let (mut accepted, mut rejected) = (0, 0);
    for path in paths {
        let raw = Command::new("objdump")
            .args(["-d", "-w", &path])
            .output()
            .unwrap();
        assert!(raw.status.success());
        let text = String::from_utf8_lossy(&raw.stdout);
        let (mut a, mut r) = (0, 0);
        // Objdump supplies boundaries; iced supplies an independent reference decode.
        for line in text.lines() {
            let parts: Vec<_> = line.split('\t').collect();
            if parts.len() < 3 {
                continue;
            }
            let bytes: Vec<u8> = parts[1]
                .split_whitespace()
                .filter_map(|b| u8::from_str_radix(b, 16).ok())
                .collect();
            if bytes.is_empty() {
                continue;
            }
            let mut reference = Decoder::with_ip(64, &bytes, 0, DecoderOptions::NONE);
            let insn = reference.decode();
            if insn.is_invalid() {
                continue;
            }
            match x86::decode(&bytes) {
                Ok(i) => {
                    assert_eq!(i.len, insn.len(), "{path}: {line}");
                    a += 1;
                }
                Err(_) => r += 1,
            }
        }
        exported_prologues(&path);
        eprintln!("{path}: {a} matched, {r} rejected");
        accepted += a;
        rejected += r;
    }
    eprintln!("TOTAL {accepted} matched, {rejected} rejected");
    assert!(accepted > 100_000);
}
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn deterministic_encoding_corpus() {
    use iced_x86::{Decoder, DecoderOptions};
    let mut state = 0x98173837472u64;
    let mut compared = 0;
    for _ in 0..500_000 {
        let mut bytes = [0u8; 15];
        for b in &mut bytes {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *b = state as u8;
        }
        match state % 5 {
            0 => {
                bytes[0] = 0x66;
                bytes[1] = 0x48;
            }
            1 => {
                bytes[0] = 0xc5;
                bytes[1] = 0xf8;
            }
            2 => {
                bytes[0] = 0xc4;
                bytes[1] = 0xe3;
                bytes[2] = 0x79;
            }
            3 => {
                bytes[0] = 0x62;
                bytes[1] = 0xf1;
                bytes[2] = 0x7c;
                bytes[3] = 0x48;
            }
            _ => {}
        }
        let mut decoder = Decoder::with_ip(64, &bytes, 0, DecoderOptions::NONE);
        let reference = decoder.decode();
        if reference.is_invalid() {
            continue;
        }
        if let Ok(i) = verihook::engine::x86::decode(&bytes) {
            assert_eq!(i.len, reference.len(), "{bytes:02x?}");
            compared += 1;
        }
    }
    eprintln!("deterministic encoding corpus: {compared} matched");
    assert!(compared > 50000);
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn exported_prologues(path: &str) {
    use iced_x86::{Decoder, DecoderOptions};
    use std::process::Command;
    use verihook::engine::x86;
    let elf = std::fs::read(path).unwrap();

    let u64at = |p: usize| u64::from_le_bytes(elf[p..p + 8].try_into().unwrap()) as usize;
    let u16at = |p: usize| u16::from_le_bytes(elf[p..p + 2].try_into().unwrap()) as usize;
    let headers = u64at(32);
    let size = u16at(54);
    let count = u16at(56);
    let symbols = Command::new("readelf")
        .args(["--dyn-syms", "-W", path])
        .output()
        .unwrap();
    assert!(symbols.status.success());
    let mut hotpatch = 0;
    let (mut exported, mut matched, mut rejected, mut relocated) = (0, 0, 0, 0);
    for line in String::from_utf8_lossy(&symbols.stdout).lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        if f.len() < 8 || !matches!(f[3], "FUNC" | "IFUNC") || f[6] == "UND" {
            continue;
        }
        exported += 1;
        let address = usize::from_str_radix(f[1], 16).unwrap();
        let offset = (0..count).find_map(|i| {
            let h = headers + size * i;
            let kind = u32::from_le_bytes(elf[h..h + 4].try_into().unwrap());
            let flags = u32::from_le_bytes(elf[h + 4..h + 8].try_into().unwrap());
            let va = u64at(h + 16);
            let len = u64at(h + 32);
            if kind == 1 && flags & 1 != 0 && address >= va && address - va < len {
                Some((u64at(h + 8) + address - va, len - (address - va)))
            } else {
                None
            }
        });
        let Some((offset, available)) = offset else {
            rejected += 1;
            continue;
        };
        let bytes = &elf[offset..offset + available.min(32)];
        if offset >= 5
            && verihook::engine::hotpatch::validate(&elf[offset - 5..offset], bytes, address as u64)
                .is_ok()
        {
            hotpatch += 1;
        }
        let mut pos = 0;
        let mut supported = true;
        while pos < bytes.len().min(16) {
            let mut reference = Decoder::with_ip(
                64,
                &bytes[pos..],
                (address + pos) as u64,
                DecoderOptions::NONE,
            );
            let expected = reference.decode();
            match x86::decode(&bytes[pos..]) {
                Ok(i) if !expected.is_invalid() => {
                    assert_eq!(i.len, expected.len(), "{path}: {} + {pos}", f[7]);
                    pos += i.len;
                    if i.terminal {
                        break;
                    }
                }
                _ => {
                    supported = false;
                    break;
                }
            }
        }
        if supported {
            matched += 1;
        } else {
            rejected += 1;
        }
        if let Ok(b) = x86::relocate(bytes, address as u64, address as u64 + 0x10000, 8) {
            x86::validate(bytes, address as u64, address as u64 + 0x10000, &b).unwrap();
            relocated += 1;
        }
    }
    eprintln!(
        "EXPORTS {path}: {exported} symbols, {matched} supported prologues, \
         {rejected} rejected, {relocated} relocatable 8-byte windows (aliases included); \
         {hotpatch} hotpatch candidates (ownership still required)"
    );
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn invalid_and_unsupported_x86() {
    use iced_x86::{Decoder, DecoderOptions};
    use verihook::engine::x86;
    let mut oversized = [0x66; 16];
    oversized[15] = 0x90;
    for code in [
        &[0xf0, 0x90][..],
        &[0xf0, 0x0f, 0x1f, 0],
        &[0xf0, 0x89, 0],
        &[0xf0, 0x01, 0xc0],
        &[0x8d, 0xc0],
        &[0xff, 0xd8],
        &[0xff, 0xf8],
        &[0xfe, 0xd0],
        &oversized,
    ] {
        assert!(Decoder::new(64, code, DecoderOptions::NONE)
            .decode()
            .is_invalid());
        assert!(x86::decode(code).is_err(), "{code:x?}");
    }
    // Valid hardware instructions can still be unsafe or ambiguous to relocate.
    for code in [
        &[0xff, 0xd0][..],
        &[0xff, 0x18],
        &[0x66, 0x66, 0x90],
        &[0xf2, 0xf3, 0x90],
    ] {
        assert!(!Decoder::new(64, code, DecoderOptions::NONE)
            .decode()
            .is_invalid());
        assert!(x86::decode(code).is_err());
    }
    let window = [0x90, 0x90, 0x90, 0xff, 0xd0];
    let mut reference = Decoder::new(64, &window, DecoderOptions::NONE);
    for _ in 0..3 {
        assert_eq!(reference.decode().len(), 1);
    }
    assert_eq!(reference.decode().code(), iced_x86::Code::Call_rm64);
    assert!(x86::relocate(&window, 0x1000, 0x2000, 5).is_err());
}
