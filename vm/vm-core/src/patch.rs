// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use super::Lddw;
use PatchError::*;

#[derive(Debug, PartialEq)]
pub(crate) enum PatchError {
    Invalid(usize, &'static str),
    MissingHelper(usize, u32),
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Insn {
    pub code: u8,
    pub regs: u8,
    pub off: i16,
    pub imm: i32,
}

const SRC_SHIFT: u8 = if cfg!(target_endian = "little") { 4 } else { 0 };

// The caller's bytecode can be unaligned. Decode its bytes into this native layout.
const _: () = assert!(size_of::<Insn>() == 8 && align_of::<Insn>() == 4);

pub const fn insn(code: u8, regs: u8, off: i16, imm: i32) -> Insn {
    Insn {
        code,
        regs,
        off,
        imm,
    }
}

impl Insn {
    /// Encode a classic BPF sock_filter (u16 opcode, jt, jf, u32 k) in the
    /// same eight bytes. The register and offset fields have no eBPF meaning here.
    pub const fn classic(op: u16, jt: u8, jf: u8, k: u32) -> Self {
        let [code, regs] = op.to_ne_bytes();
        insn(code, regs, i16::from_ne_bytes([jt, jf]), k as i32)
    }

    pub(crate) const fn from_bytes([code, regs, o0, o1, i0, i1, i2, i3]: [u8; 8]) -> Self {
        let off = i16::from_ne_bytes([o0, o1]);
        insn(code, regs, off, i32::from_ne_bytes([i0, i1, i2, i3]))
    }

    pub fn src(&self) -> u8 {
        (self.regs >> SRC_SHIFT) & 15
    }
}

// uBPF has 64 slots. Slot zero is reserved by the bpftime adapter.
// Registration order determines the slot, including repeated public IDs.
pub struct Helpers {
    pub slots: [(Option<u32>, usize); 63],
    count: usize,
    pub lddw: Lddw,
}

impl Helpers {
    pub(crate) fn new() -> Self {
        Self {
            slots: [(None, 0); 63],
            count: 0,
            lddw: Lddw::default(),
        }
    }

    pub fn register(&mut self, id: u32) -> Option<(u32, &mut usize)> {
        // A failed re-registration at capacity must not reuse the old slot.
        if let Some(old) = self.slot(id) {
            self.slots.get_mut(old)?.0 = None;
        }
        let (key, target) = self.slots.get_mut(self.count)?;
        *key = Some(id);
        self.count += 1;
        Some((self.count as u32, target))
    }

    fn slot(&self, id: u32) -> Option<usize> {
        self.slots.iter().position(|&(key, _)| key == Some(id))
    }

    pub(crate) fn target(&self, id: Option<u32>) -> Option<(usize, usize)> {
        let Some(id) = id else {
            return Some((63, self.lddw.val? as usize));
        };
        let slot = self.slot(id)?;
        Some((slot, self.slots.get(slot)?.1)).filter(|&(_, addr)| addr != 0)
    }

    pub fn patch(&self, code: &mut [Insn]) -> Result<(), PatchError> {
        let lddw = &self.lddw;
        let mut words = code.iter_mut().enumerate();
        while let Some((pc, insn)) = words.next() {
            let (src, id, invalid) = (insn.src(), insn.imm as u32, |msg| Invalid(pc, msg));
            match (insn.code, src) {
                // Local calls contain signed relative offsets, not helper IDs.
                (0x85, 0) if insn.imm < 0 => return Err(invalid("invalid call immediate")),
                (0x85, 0) => {
                    insn.imm = self.target(Some(id)).ok_or(MissingHelper(pc, id))?.0 as i32 + 1
                }
                (0x18, _) => {
                    let (_, hi) = words.next().ok_or(invalid("truncated lddw"))?;
                    let map = if src <= 2 { lddw.fd } else { lddw.idx };
                    let (resolve, msg) = match src {
                        0 => continue, // Both immediate halves are already in place.
                        1 | 2 | 5 | 6 => (map, "missing lddw map resolver"),
                        3 => (lddw.var, "missing lddw var_addr"),
                        4 => (lddw.code, "missing lddw code_addr"),
                        _ => return Err(invalid("unsupported lddw src_reg")),
                    };
                    let mut value = resolve.ok_or(invalid(msg))?(id);
                    if matches!(src, 2 | 6) {
                        let val = lddw.val.ok_or(invalid("missing lddw map_val"))?;
                        value = val(value).wrapping_add_signed(hi.imm as i64);
                    }
                    insn.regs &= !(15 << SRC_SHIFT);
                    (insn.imm, hi.imm) = (value as i32, (value >> 32) as i32);
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" fn addr(id: u32) -> u64 {
        (1 << 32) + id as u64
    }
    extern "C" fn idx(id: u32) -> u64 {
        2 * addr(id)
    }
    extern "C" fn value(map: u64) -> u64 {
        map + 10
    }

    #[test]
    fn negative_call_does_not_alias_max_id() {
        let mut h = Helpers::new();
        assert_eq!(h.register(u32::MAX).map(|(slot, _)| slot), Some(1));
        let mut call = [insn(0x85, 0, 0, -1)];
        assert_eq!(
            h.patch(&mut call),
            Err(Invalid(0, "invalid call immediate"))
        );
        // A reserved slot has no callable target until registration succeeds.
        assert!(h.register(7).is_some());
        call[0].imm = 7;
        assert_eq!(h.patch(&mut call), Err(MissingHelper(0, 7)));
    }

    #[test]
    fn lddw_forms() {
        let mut h = Helpers::new();
        h.lddw = Lddw {
            fd: Some(addr),
            idx: Some(idx),
            val: Some(value),
            var: Some(idx),
            code: Some(addr),
        };
        let a = addr(7);
        for (src, expected) in [0xffff_fffe_0000_0007, a, a + 8, 2 * a, a, 2 * a, 2 * a + 8]
            .into_iter()
            .enumerate()
        {
            let dst = 3 << (4 - SRC_SHIFT);
            let mut pair = [
                insn(0x18, (src as u8) << SRC_SHIFT | dst, 0, 7),
                insn(0, 0, 0, -2),
            ];
            assert_eq!(h.patch(&mut pair), Ok(()));
            assert_eq!(pair[0].regs, dst);
            assert_eq!(
                (pair[1].imm as u64) << 32 | pair[0].imm as u32 as u64,
                expected
            );
        }
    }
}
