// SPDX-License-Identifier: MIT
pub type Regs = [u64; 21];
pub type Gprs = [u64; 23];
pub type Word = core::sync::atomic::AtomicU8;
pub const ALIGN: usize = 1;
pub const BREAK: u32 = 0xcc;

pub const PC: usize = 16;
pub const SP: usize = 15;
pub const RESULT: usize = 13;
// x86 pt_regs orders AX differently from the signal frame.
pub const RETVAL: usize = 10;
pub const ARGS: &[usize] = &[14, 13, 12, 11, 9, 8];

pub fn snapshot(r: Gprs) -> Regs {
    let [r8, r9, r10, r11, r12, r13, r14, r15, di, si, bp, bx, dx, ax, cx, sp, ip, flags, cs, ..] =
        r;
    let ss = cs >> 48;
    let cs = cs & 0xffff;
    [
        r15, r14, r13, r12, bp, bx, r11, r10, r9, r8, ax, cx, dx, si, di, 0, ip, cs, flags, sp, ss,
    ]
}

// Only relocate complete, position-independent entry instructions.
pub fn decode(word: u32) -> Option<(usize, bool)> {
    let bytes = word.to_le_bytes();
    let prefix = usize::from(matches!(bytes[0], 0x40..=0x4f));
    let op = bytes[prefix];
    let len = match op {
        0x50..=0x57 | 0x90 => 1,
        0x31 | 0x33 | 0x83 | 0x85 | 0x89 | 0x8b | 0x8d | 0xc1 => {
            let modrm = bytes[prefix + 1];
            let mode = modrm >> 6;
            let rm = modrm & 7;
            let sib = mode != 3 && rm == 4;
            // RIP-relative, no base, disp32, or LEA without memory.
            let no_base = mode == 0 && (rm == 5 || sib && bytes[prefix + 2] & 7 == 5);
            crate::return_if!(no_base || mode == 2 || mode == 3 && op == 0x8d, None);
            2 + usize::from(sib) + usize::from(mode == 1) + usize::from(matches!(op, 0x83 | 0xc1))
        }
        _ if bytes == [0xf3, 0x0f, 0x1e, 0xfa] => 4,
        _ => return None,
    };
    Some((prefix + len, false))
}

#[test]
fn compiler_prologues() {
    let decode_bytes = |bytes: &[u8]| crate::patch::instruction(bytes.len(), |i| bytes[i]);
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
