// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use super::Lddw;
use PatchError::*;

#[derive(Debug, PartialEq)]
pub enum PatchError {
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
    // The caller's bytecode need not be aligned for Insn.
    pub(super) const fn decode([code, regs, a, b, c, d, e, f]: [u8; 8]) -> Self {
        insn(
            code,
            regs,
            i16::from_ne_bytes([a, b]),
            i32::from_ne_bytes([c, d, e, f]),
        )
    }

    /// Encode a classic BPF sock_filter (u16 opcode, jt, jf, u32 k) in the
    /// same eight bytes. The register and offset fields have no eBPF meaning here.
    pub const fn classic(op: u16, jt: u8, jf: u8, k: u32) -> Self {
        let [code, regs] = op.to_ne_bytes();
        insn(code, regs, i16::from_ne_bytes([jt, jf]), k as i32)
    }

    pub fn src(&self) -> u8 {
        (self.regs >> SRC_SHIFT) & 15
    }
}

// uBPF has 64 slots. Slot zero is reserved by the bpftime adapter.
// Registration order determines the slot, including repeated public IDs.
pub struct Helpers {
    pub ids: [Option<u32>; 63],
    pub targets: [usize; 63],
    count: usize,
    pub lddw: Lddw,
}

impl Helpers {
    pub fn new() -> Self {
        Self {
            ids: [None; 63],
            targets: [0; 63],
            count: 0,
            lddw: Lddw::default(),
        }
    }
    pub fn register(&mut self, id: u32) -> Option<(u32, &mut usize)> {
        // A failed re-registration at capacity must not reuse the old slot.
        if let Some(old) = self.slot(id) {
            *self.ids.get_mut(old)? = None;
        }
        let target = self.targets.get_mut(self.count)?;
        *self.ids.get_mut(self.count)? = Some(id);
        self.count += 1;
        Some((self.count as u32, target))
    }

    fn slot(&self, id: u32) -> Option<usize> {
        self.ids.iter().position(|&key| key == Some(id))
    }

    pub fn target(&self, id: Option<u32>) -> Option<(usize, usize)> {
        let Some(id) = id else {
            return Some((63, self.lddw.val? as usize));
        };
        let slot = self.slot(id)?;
        let addr = *self.targets.get(slot)?;
        (addr != 0).then_some((slot, addr))
    }

    pub fn patch(&self, code: &mut [Insn]) -> Result<(), PatchError> {
        let mut words = code.iter_mut().enumerate();
        while let Some((pc, insn)) = words.next() {
            let src = insn.src();
            match (insn.code, src) {
                // Local calls contain signed relative offsets, not helper IDs.
                (0x85, 0) => {
                    if insn.imm < 0 {
                        return Err(Invalid(pc, "invalid call immediate"));
                    }
                    let id = insn.imm as u32;
                    let slot = self.slot(id).ok_or(MissingHelper(pc, id))?;
                    insn.imm = slot as i32 + 1;
                }
                (0x18, _) => {
                    let (_, hi) = words.next().ok_or(Invalid(pc, "truncated lddw"))?;
                    let id = insn.imm as u32;
                    let h = &self.lddw;
                    let value = match src {
                        0 => continue, // Both immediate halves are already in place.
                        1 | 2 | 5 | 6 => {
                            let map = if src <= 2 { h.fd } else { h.idx };
                            let resolve = map.ok_or(Invalid(pc, "missing lddw map resolver"))?;
                            if src == 1 || src == 5 {
                                resolve(id)
                            } else {
                                let val = h.val.ok_or(Invalid(pc, "missing lddw map_val"))?;
                                val(resolve(id)).wrapping_add_signed(hi.imm as i64)
                            }
                        }
                        3 => h.var.ok_or(Invalid(pc, "missing lddw var_addr"))?(id),
                        4 => h.code.ok_or(Invalid(pc, "missing lddw code_addr"))?(id),
                        _ => return Err(Invalid(pc, "unsupported lddw src_reg")),
                    };
                    insn.regs &= !(15 << SRC_SHIFT);
                    insn.imm = value as i32;
                    hi.imm = (value >> 32) as i32;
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
