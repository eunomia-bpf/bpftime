// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::Instruction;
pub type Regs = [u64; 21];
pub type Gprs = [i64; 23];
pub const BREAK: u32 = 0xcc;

pub fn pc(r: &Gprs) -> usize {
    (r[16] as usize).wrapping_sub(1)
}
pub fn set_pc(r: &mut Gprs, ip: usize) {
    r[16] = ip as i64
}
pub fn sp(r: &Gprs) -> u64 {
    r[15] as u64
}
pub fn ra(r: &mut Gprs) -> *mut u64 {
    sp(r) as *mut u64
}
pub fn snapshot(r: &Gprs, ip: usize) -> Regs {
    let mut out = [0; 21];
    for (dst, src) in out
        .iter_mut()
        .zip([7, 6, 5, 4, 10, 11, 3, 2, 1, 0, 13, 14, 12, 9, 8])
    {
        *dst = r[src] as u64;
    }
    out[16] = ip as u64;
    out[17] = r[18] as u64 & 0xffff;
    out[18] = r[17] as u64;
    out[19] = sp(r);
    out[20] = (r[18] as u64) >> 48;
    out
}
pub fn arg(r: &Regs, n: usize) -> Option<u64> {
    [14, 13, 12, 11, 9, 8]
        .get(n)
        .and_then(|&i| r.get(i).copied())
}
pub fn retval(r: &Regs) -> u64 {
    r[10]
}
pub fn finish(r: &mut Gprs, value: u64, ret: u64) {
    r[16] = ret as i64;
    r[15] += 8;
    r[13] = value as i64;
}

// Only relocate complete, position-independent entry instructions.
pub fn decode(byte: impl Fn(usize) -> Option<u8>) -> Option<Instruction> {
    let first = byte(0)?;
    let prefix = usize::from(matches!(first, 0x40..=0x4f));
    let op = if prefix == 0 { first } else { byte(1)? };
    let len = prefix
        + match op {
            0x50..=0x57 | 0x90 => 1,
            0x31 | 0x33 | 0x83 | 0x85 | 0x89 | 0x8b | 0x8d | 0xc1 => {
                let modrm = byte(prefix + 1)?;
                let mode = modrm >> 6;
                let rm = modrm & 7;
                let sib = mode != 3 && rm == 4;
                let disp = match mode {
                    0 if rm == 5 => return None,                 // RIP-relative
                    0 if sib && byte(prefix + 2)? & 7 == 5 => 4, // no base
                    1 => 1,
                    2 => 4,
                    3 if op == 0x8d => return None, // LEA requires memory
                    _ => 0,
                };
                2 + usize::from(sib) + disp + usize::from(matches!(op, 0x83 | 0xc1))
            }
            0xf3 if prefix == 0 && [byte(1)?, byte(2)?, byte(3)?] == [0x0f, 0x1e, 0xfa] => 4,
            _ => return None,
        };
    // The relocation slot stores one word. Never copy a partial instruction.
    if len > size_of::<u32>() {
        return None;
    }
    let mut bytes = [0; 4];
    for (i, dst) in bytes.iter_mut().take(len).enumerate() {
        *dst = byte(i)?;
    }
    let orig = u32::from_le_bytes(bytes);
    Some(Instruction {
        orig,
        len,
        trap: BREAK,
        emulate: false,
    })
}
#[test]
fn compiler_prologues() {
    let decode_bytes = |bytes: &[u8]| decode(|i| bytes.get(i).copied());
    for bytes in [
        &[0x48, 0x8d, 0x04, 0x7e][..], // simple_add: lea rax, [rsi+rdi*2]
        &[0x48, 0x8d, 0x47, 1],        // late target: lea rax, [rdi+1]
        &[0x8d, 0x44, 0x24, 8],
        &[0x48, 0x8b, 0x04, 0x24],
        &[0x48, 0x83, 0xec, 8],
        &[0x48, 0xc1, 0xe7, 0x20],
    ] {
        let insn = decode_bytes(bytes).unwrap();
        assert_eq!(insn.len, bytes.len());
        assert_eq!(&insn.orig.to_le_bytes()[..insn.len], bytes);
    }
    assert!(decode_bytes(&[0x8d, 0xc0]).is_none());
    assert!(decode_bytes(&[0x48, 0x8d, 0x05, 0, 0, 0, 0]).is_none());
    assert!(decode_bytes(&[0x48, 0x8d, 0x44, 0x24, 8]).is_none());
    assert!(decode_bytes(&[0x8d, 0x04, 0x25, 0, 0, 0, 0]).is_none());
}
