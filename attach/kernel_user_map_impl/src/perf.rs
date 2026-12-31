// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use bpftime_vm::{insn as op, Insn};

pub(super) const PAYLOAD: i32 = 448;

pub(super) fn ring_attr(map_id: i32) -> [u64; 6] {
    let mut raw = *b"\0\0\0\0ku_perf_id_\0\0\0\0\0\0\0\0\0";
    let mut buf = core::fmt::NumBuffer::new();
    let digits = map_id.unsigned_abs().format_into(&mut buf).as_bytes();
    let len = digits.len().min(4);
    raw[15..15 + len].copy_from_slice(&digits[..len]);
    let word = |off| u64::from_ne_bytes(raw[off..off + 8].try_into().unwrap_or([0; 8]));
    [31, 1 << 52, 0, word(0), word(8), word(16)]
}
// Fixed transporter BTF, one row per type. IDs 7 and 9 are callback and entry.
#[repr(C, packed)]
pub(super) struct Btf(u16, u8, u8, [u32; 40], [u8; 67]);
pub(super) static BTF: Btf = Btf(
    0xeb9f,
    1,
    0,
    [
        24,
        0,
        140,
        140,
        67, // header, types and strings
        1,
        4 << 24,
        0, // struct bpf_dynptr
        0,
        2 << 24,
        1, // bpf_dynptr *
        0,
        2 << 24,
        0, // void *
        12,
        1 << 24,
        8,
        0x01000040, // long
        17,
        1 << 24,
        4,
        0x01000020, // int
        0,
        (13 << 24) | 2,
        4,
        21,
        2,
        28,
        3, // long (dynptr, context)
        36,
        12 << 24,
        6, // transporter_cb
        0,
        (13 << 24) | 1,
        5,
        51,
        3, // int (ctx)
        55,
        (12 << 24) | 1,
        8, // transporter
    ],
    *b"\0bpf_dynptr\0long\0int\0dynptr\0context\0transporter_cb\0ctx\0transporter\0",
);
const BODY: usize = 2 + 1 + PAYLOAD as usize / 8;
pub(super) const CALLBACK: u32 = (BODY + 27) as u32;
pub(super) fn program(ring_fd: i32, perf_fd: i32) -> [Insn; CALLBACK as usize + 20] {
    // Clear the length and payload on the BPF stack before draining
    // one record. The second byte encodes source:destination registers.
    let zero = op(0, 0, 0, 0);
    let mut code = [zero; CALLBACK as usize + 20];
    code[..2].copy_from_slice(&[op(0xbf, 0x16, 0, 0), op(0xb7, 1, 0, 0)]);
    for (idx, insn) in code[2..BODY].iter_mut().enumerate() {
        *insn = op(0x7b, 0x1a, -8 * (idx as i16 + 1), 0);
    }
    let length = -(PAYLOAD as i16 + 8);
    // Keep LDDW pairs and each helper's argument setup together.
    let body = [
        op(0xbf, 0xa3, 0, 0),
        op(0x07, 3, 0, -PAYLOAD - 8),
        op(0x18, 0x11, 0, ring_fd),
        zero,
        op(0x18, 0x42, 0, 22),
        zero,
        op(0xb7, 4, 0, 0),
        op(0x85, 0, 0, 209), // user_ringbuf_drain
        op(0x67, 0, 0, 32),
        op(0xc7, 0, 0, 32),
        op(0xb7, 1, 0, 1),
        op(0x6d, 1, 13, 0),
        op(0xbf, 0xa4, 0, 0),
        op(0x07, 4, 0, -PAYLOAD),
        op(0x79, 0xa5, length, 0),
        op(0xb7, 1, 0, PAYLOAD + 1),
        op(0x2d, 0x51, 2, 0),
        op(0xb7, 5, 0, PAYLOAD),
        op(0x7b, 0x5a, length, 0),
        op(0xbf, 0x61, 0, 0),
        op(0x18, 0x12, 0, perf_fd),
        zero,
        op(0x18, 3, 0, -1),
        zero,
        op(0x85, 0, 0, 25),
        op(0xb7, 0, 0, 0),
        op(0x95, 0, 0, 0), // perf_event_output
        // Callback reads the length, checks it, then copies the payload.
        op(0xbf, 0x27, 0, 0),
        op(0xbf, 0x16, 0, 0),
        op(0xb7, 8, 0, 0),
        op(0xbf, 0x71, 0, 0),
        op(0xb7, 2, 0, 8),
        op(0xbf, 0x63, 0, 0),
        op(0xb7, 4, 0, 0),
        op(0xb7, 5, 0, 0),
        op(0x85, 0, 0, 201),
        op(0x6d, 8, 8, 0),
        op(0x79, 0x72, 0, 0),
        op(0x25, 2, 6, PAYLOAD),
        op(0x07, 7, 0, 8),
        op(0xbf, 0x71, 0, 0),
        op(0xbf, 0x63, 0, 0),
        op(0xb7, 4, 0, 8),
        op(0xb7, 5, 0, 0),
        op(0x85, 0, 0, 201),
        op(0xb7, 0, 0, 1),
        op(0x95, 0, 0, 0),
    ];
    code[BODY..].copy_from_slice(&body);
    code
}
