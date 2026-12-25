use inline_hook_core::{aarch64 as arm, elf, maps, validator, x86};

fn exercise(data: &[u8]) {
    let mut bytes = [0; 8];
    let n = data.len().min(8);
    bytes[..n].copy_from_slice(&data[..n]);
    let bits = u64::from_le_bytes(bytes);
    let pc = 0x100000;
    let dst = if bits & 1 == 0 { 0x104000 } else { bits & !3 };
    if let Ok(i) = x86::decode(data) {
        assert!((1..=data.len().min(15)).contains(&i.len));
    }
    if let Ok(mut b) = x86::relocate(data, pc, dst, 1 + (bits as usize % 16)) {
        if validator::x86(data, pc, dst, &b).is_ok() {
            let index = bits as usize % b.len;
            b.bytes[index] ^= 1;
            assert!(validator::x86(data, pc, dst, &b).is_err());
        }
    }
    if let Ok(w) = arm::relocate(bits as u32, pc, dst) {
        assert!(arm::validate(bits as u32, w, pc, dst).is_ok());
    }
    let _ = elf::headers(data);
    let image = elf::Image {
        base: 0,
        machine: if bits & 1 == 0 { 62 } else { 183 },
        segments: [elf::Segment {
            address: 0,
            bytes: data,
        }],
    };
    let _ = image.find(data, b"foo");
    let _ = image.read(bits, n);
    let _ = maps::lookup(data, bits as usize, n);
    let (mut line, mut used, mut trunc) = ([0u8; 512], 0, false);
    for part in data.split_inclusive(|&b| b == b'\n') {
        let nl = maps::push_line(&mut line, &mut used, &mut trunc, part);
        assert!(used <= line.len());
        if nl {
            let _ = maps::parse_line(&line[..used]);
            (used, trunc) = (0, false);
        }
    }
    if used != 0 {
        let _ = maps::parse_line(&line[..used]);
    }
}

#[cfg(fuzzer)]
#[no_mangle]
pub unsafe extern "C" fn LLVMFuzzerTestOneInput(ptr: *const u8, size: usize) -> i32 {
    exercise(std::slice::from_raw_parts(ptr, size));
    0
}

#[cfg(not(fuzzer))]
fn main() {
    let mut seed = 0x7bb1_1e12_3456_9abcu64;
    let mut buf = [0; 256];
    let mut elf = [0u8; 256];
    for (i, v) in [5u64, 128, 10, 16, 6, 144, 7, 192, 8, 24, 0, 0]
        .iter()
        .enumerate()
    {
        elf[i * 8..][..8].copy_from_slice(&v.to_le_bytes());
    }
    elf[128..132].copy_from_slice(b"foo\0");
    elf[192] = 240;
    elf[200] = 7;
    let seeds: &[&[u8]] = &[
        &elf,
        b"1000-2000 r-xp\n8000-9000 rw-p\n",
        b"\x48\x83\xec\x20\x90",
        b"\xc5\xf8\x77\x90\x90",
        b"\x90\x90\x90\xff\xd0",
        b"\x1f\x20\x03\xd5",
        b"\x00\x00\x00\x14",
    ];
    for input in seeds {
        exercise(input);
    }
    for i in 0..32768 {
        for b in &mut buf {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *b = seed as u8;
        }
        let n = if i % 2 == 0 {
            seed as usize % 257
        } else {
            let input = seeds[(i / 2) % seeds.len()];
            buf[..input.len()].copy_from_slice(input);
            buf[seed as usize % input.len()] ^= 1 << (i % 8);
            input.len()
        };
        exercise(&buf[..n]);
    }
    println!("{} deterministic inputs passed", 32768 + seeds.len());
}
