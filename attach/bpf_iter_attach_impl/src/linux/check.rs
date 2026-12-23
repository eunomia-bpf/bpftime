// SPDX-License-Identifier: MIT
//! Synthetic tasks have no kernel pointer graph. Only allow direct loads from
//! known objects. CO-RE helper reads use the fault-safe runtime path.
#![forbid(unsafe_code)]
use super::{offset_of, TaskStruct};
fn populated(start: usize, end: usize) -> bool {
    [
        (offset_of!(TaskStruct, pid), 4),
        (offset_of!(TaskStruct, tgid), 4),
        (offset_of!(TaskStruct, comm), 16),
        (offset_of!(TaskStruct, __state), 4),
        (offset_of!(TaskStruct, nvcsw), 8),
        (offset_of!(TaskStruct, nivcsw), 8),
        (offset_of!(TaskStruct, se.sum_exec_runtime), 8),
    ]
    .into_iter()
    .any(|(off, width)| start >= off && end <= off + width)
}
const CTX: u64 = 1;
const META: u64 = 2;
const MAYBE_TASK: u64 = 4;
const TASK: u64 = 12;
const REACH: u64 = 1 << 63;

fn join(dest: &mut u64, from: u64) {
    if *dest == 0 {
        *dest = from
    } else {
        *dest &= from
    }
}

// Four bits per register. A forward join retains only facts common to both
// paths, including whether the EOF null check dominates a task load.
pub(super) fn loads(code: &[u8], states: &mut [u64]) -> bool {
    let mut regs = REACH | (CTX << 4);
    let mut payload = false;
    for (pc, w) in code.as_chunks::<8>().0.iter().enumerate() {
        let Some(state) = states.get_mut(pc) else {
            return false;
        };
        if payload {
            if *state != 0 || w[0] != 0 {
                return false;
            }
            payload = false;
            continue;
        }
        if regs != 0 {
            join(state, regs)
        }
        regs = *state;
        let op = w[0];
        payload = op == 0x18;
        if regs == 0 {
            continue;
        }
        let d = (w[1] & 15) * 4;
        let s = (w[1] >> 4) * 4;
        if d > 40 || s > 40 {
            return false;
        }
        let off = i16::from_le_bytes([w[2], w[3]]);
        let src = (regs >> s) & 15;
        let mut result = 0;
        let width = match op & 24 {
            0 => 4,
            8 => 2,
            16 => 1,
            _ => 8,
        };
        match op & 7 {
            1 => {
                if !matches!(op & 0xe0, 0x60 | 0x80) {
                    return false;
                }
                if s == 40 {
                    if off < -512 || off > -width {
                        return false;
                    }
                } else {
                    let end = i32::from(off) + i32::from(width);
                    if off < 0 {
                        return false;
                    }
                    match src {
                        CTX if end <= 16 => {
                            if width == 8 {
                                result = match off {
                                    0 => META,
                                    8 => MAYBE_TASK,
                                    _ => 0,
                                }
                            }
                        }
                        META if end <= 24 => {}
                        TASK if populated(off as usize, end as usize) => {}
                        _ => return false,
                    }
                }
            }
            2 | 3 => {
                if d != 40 || off < -512 || off > -width || op & 0xe0 != 0x60 {
                    return false;
                }
                continue;
            }
            5 | 6 => {
                if op == 0x95 {
                    regs = 0;
                    continue;
                }
                if op == 0x85 {
                    if s != 0 {
                        return false;
                    }
                    regs &= !0xffffff;
                    continue;
                }
                // Only JA and conditional jumps use the signed 16-bit offset.
                // JMP32 JA (0x06) uses imm32 instead.
                if off < 0 || (op != 0x05 && !matches!(op >> 4, 1..=7 | 10..=13)) {
                    return false;
                }
                let Some(branch) = states.get_mut(pc + 1 + off as usize) else {
                    return false;
                };
                let mut taken = regs;
                if (regs >> d) & 15 == MAYBE_TASK && w[4..] == [0; 4] {
                    if op == 0x15 {
                        regs |= TASK << d
                    }
                    if op == 0x55 {
                        taken |= TASK << d
                    }
                }
                join(branch, taken);
                if op == 5 {
                    regs = 0
                }
                continue;
            }
            _ if op == 0xbf && off == 0 => result = src,
            _ => {}
        }
        if d == 40 {
            return false;
        }
        regs = (regs & !(15 << d)) | (result << d);
    }
    !payload
}
