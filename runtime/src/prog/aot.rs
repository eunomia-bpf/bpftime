// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::vm::{program_error, ProgState};
#[cfg(target_os = "linux")]
use crate::linux::MappedRegion;
use crate::sys::Input;
use bpftime_vm::Vm;

// Platform-specific backing allocation for relocated AOT executable text.
#[cfg(target_os = "linux")]
pub(super) type AotMap = crate::linux::MappedRegion;
#[cfg(not(target_os = "linux"))]
pub(super) type AotMap = ();

// Slots are never reused. Replacing a helper invalidates its old slot.
pub(crate) fn signal_safe(prog: &ProgState, vm: &Vm, ok: fn(u32, usize) -> bool) -> bool {
    // The bit above the slots marks the map-value callback, unsafe in a signal handler.
    let slots = vm.helper_slots();
    let good = |(idx, &(id, addr)): (usize, &(Option<u32>, usize))| {
        prog.aot_mask & (1 << idx) == 0 || id.is_some_and(|num| ok(num, addr))
    };
    prog.aot_map.is_some()
        && prog.aot_mask >> slots.len() == 0
        && slots.iter().enumerate().all(good)
}

#[cfg(target_os = "linux")]
fn load(prog: &mut ProgState, input: Input<'_>) -> Option<usize> {
    use crate::elf::Object;
    const RISCV: bool = cfg!(target_arch = "riscv64");
    const VENEER: usize = if RISCV { 24 } else { 16 };
    fn at<const N: usize>(buf: &mut [u8], off: usize) -> Option<&mut [u8; N]> {
        buf.get_mut(off..)?.first_chunk_mut()
    }

    // Invalidate the entry on failure, but keep the old mapping alive through the copy.
    prog.aot_mask = 0;
    let _prev = prog.aot_map.take();
    let vm = prog.vm.as_deref()?;
    let len = input.len();
    return_if!(!(64..=isize::MAX as usize).contains(&len), None);
    // Never re-read shared bytes after checking their structure.
    let loaded = crate::linux::with_anon(len, |copy| {
        input.read(0, copy);
        let obj = Object::parse(copy)?;
        let mut next = obj.text.len().checked_next_multiple_of(8)?;
        // Validate and apply each relocation just once, including on branch targets.
        let size = next.checked_add(obj.veneers().checked_mul(VENEER)?)?;
        let mut mask = 0u64;
        // Only this private mapping is writable, and only until publication.
        let (region, entry) = MappedRegion::build_exec(size, |bytes| {
            bytes.get_mut(..obj.text.len())?.copy_from_slice(obj.text);
            obj.relocate(|off, id, branch| {
                let (slot, addr) = vm.helper(id)?;
                mask |= 1 << slot;
                let mut dest = off;
                if branch {
                    let delta = next.checked_sub(off)?;
                    if RISCV {
                        return_if!(delta >= 0x7fff_f800, None);
                        // auipc t0,0; ld t0,16(t0); jr t0; nop; destination
                        *at(bytes, next)? =
                            0x0000_0013_0002_8067_0102_b283_0000_0297u128.to_le_bytes();
                        let pair = at(bytes, off)?;
                        let imm = ((delta as u64 + 0x800) & !0xfff) | ((delta as u64) << 52);
                        *pair = (u64::from_le_bytes(*pair) | imm).to_le_bytes();
                    } else {
                        // AArch64 B/BL has a 26-bit word displacement.
                        return_if!(delta >= 1 << 27, None);
                        *at(bytes, next)? = 0xd61f0200_58000050u64.to_le_bytes();
                        let insn = at(bytes, off)?;
                        *insn = (u32::from_le_bytes(*insn) | (delta >> 2) as u32).to_le_bytes();
                    }
                    next += VENEER;
                    dest = next - 8;
                }
                *at(bytes, dest)? = (addr as u64).to_le_bytes();
                Some(())
            })
        })?;
        Some((region, mask, entry))
    })
    .ok()??;
    (prog.aot_map, prog.aot_mask) = (Some(loaded.0), loaded.1);
    Some(loaded.2)
}

#[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
pub(crate) fn load_input(prog: &mut ProgState, input: Input<'_>) -> i32 {
    prog.reset(true);
    #[cfg(target_os = "linux")]
    let entry = load(prog, input);
    #[cfg(not(target_os = "linux"))]
    let entry: Option<usize> = None;
    prog.set_native(entry);
    prog.loaded = entry.is_some();
    return_if!(prog.loaded, 0);
    program_error(prog, c"Program %s AOT load failed", -1, false)
}

/// Load a relocated AOT ELF object from caller-owned bytes into `prog`.
pub fn load_aot_bytes(prog: &mut ProgState, bytes: &[u8]) -> i32 {
    load_input(prog, Input::Local(bytes))
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[test]
fn load_text_and_large_text() {
    use super::vm::{register_helper, rs_prog_unload};
    use crate::elf::Object;
    // ELF64 with one string table shared by sections and symbols.
    let mut elf = [0u8; 240 + 6 * 64];
    elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    elf[16..21].copy_from_slice(&[1, 0, 62, 0, 1]);
    (elf[40], elf[52]) = (240, 64);
    elf[58..64].copy_from_slice(&[64, 0, 6, 0, 1, 0]);
    let names = b"\0.rela.text\0.rela.ltext\0bpf_main\0_bpf_helper_ext_0014\0";
    elf[176..176 + names.len()].copy_from_slice(names);
    // Section 0 is null. All fields except flags fit in their low byte.
    let sections = [
        // name, type, flags, offset, size, link, info, entry size
        (0, 3, 0u32, 176, names.len() as u8, 0, 0, 0),
        (6, 1, 6, 64, 0, 0, 0, 0),             // .text
        (17, 1, 0x1000_0006, 64, 12, 0, 0, 0), // .ltext
        (0, 2, 0, 80, 72, 1, 1, 24),           // symbols
        (12, 4, 0x40, 152, 24, 4, 3, 24),      // .rela.ltext
    ];
    let chunks = elf[240 + 64..].as_chunks_mut::<64>().0;
    for (sec, (name, kind, flags, off, size, link, info, stride)) in chunks.iter_mut().zip(sections)
    {
        sec[8..12].copy_from_slice(&flags.to_le_bytes());
        (sec[0], sec[4], sec[24], sec[32], sec[40], sec[44], sec[56]) =
            (name, kind, off, size, link, info, stride);
    }
    // bpf_main, helper 14, and R_X86_64_64 for the movabs immediate.
    (elf[104], elf[108], elf[110], elf[120]) = (24, 0x12, 3, 12);
    (elf[128], elf[132]) = (33, 0x10);
    (elf[152], elf[160], elf[164]) = (2, 1, 2);
    elf[64..66].copy_from_slice(&[0x48, 0xb8]); // movabs $helper, %rax
    elf[74..76].copy_from_slice(&[0xff, 0xe0]); // jmp *%rax

    extern "C" fn helper(_: u64, num: u64, _: u64, _: u64, _: u64) -> u64 {
        num + 1
    }
    let run = |bytes: &[u8]| {
        let mut prog = ProgState::default();
        prog.init_vm(&[], &mut [], Some(c"ubpf"));
        assert_eq!(register_helper(&mut prog, 14, c"helper", helper), 0);
        assert_eq!(load_aot_bytes(&mut prog, bytes), 0);
        let Some(vm) = prog.vm.as_deref() else {
            panic!()
        };
        assert!(signal_safe(&prog, vm, |id, addr| id == 14
            && addr == helper as *const () as usize));
        assert!(!signal_safe(&prog, vm, |_, _| false));
        let mut mem = [0u8; 41];
        let mut out = 0u64;
        assert_eq!(crate::tests::exec_aot(&prog, &mut mem, &mut out), 0);
        assert_eq!(out, 42);
        assert!(load_aot_bytes(&mut prog, &bytes[..1]) < 0);
        assert!(prog.aot_map.is_none());
        rs_prog_unload(&mut prog, true);
    };
    run(&elf);
    const TEXT_SIZE: usize = 240 + 2 * 64 + 32;
    const RELA: usize = 240 + 5 * 64;
    // Truncated table, bad stride, duplicate text, and out-of-range section indices.
    assert!(Object::parse(&elf[..elf.len() - 1]).is_none());
    for (field, value) in [
        (TEXT_SIZE, 12),
        (RELA, 1),
        (RELA + 44, 2),
        (110, 2),
        (58, 8),
        (RELA + 44, 6),
        (RELA + 40, 6),
        (134, 6),
    ] {
        let mut bad = elf;
        bad[field] = value;
        assert!(Object::parse(&bad).is_none(), "field {field}");
    }
    // Even a correctly named .rela.text must not target the empty section.
    (elf[RELA], elf[RELA + 44]) = (1, 2);
    assert!(Object::parse(&elf).is_none());
    (elf[TEXT_SIZE], elf[TEXT_SIZE + 64], elf[110]) = (12, 0, 2);
    run(&elf);
}
