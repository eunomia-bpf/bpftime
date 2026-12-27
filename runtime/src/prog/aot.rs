// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::vm::{program_error, Native, ProgState};
use crate::{map::Key, *};
use bpftime_vm::Vm;

#[cfg(target_os = "linux")]
fn take_map(p: &mut ProgState) -> Option<bpftime_attach_common::linux::MappedRegion> {
    p.aot_mask = 0;
    unsafe { bpftime_attach_common::linux::MappedRegion::take(&mut p.aot_map, &mut p.aot_len) }
}

pub(crate) fn unload(p: &mut ProgState) {
    #[cfg(target_os = "linux")]
    let _ = take_map(p);
    #[cfg(not(target_os = "linux"))]
    {
        p.aot_mask = 0;
    }
}

// Slots are never reused. Replacing a helper invalidates its old slot.
pub(crate) fn signal_safe(p: &ProgState, vm: &Vm, ok: fn(u32, *const c_void) -> bool) -> bool {
    // The bit above the slots marks the map-value callback, unsafe in a signal handler.
    let slots = vm.helper_slots();
    !p.aot_map.is_null()
        && p.aot_mask >> slots.len() == 0
        && slots
            .iter()
            .enumerate()
            .all(|(i, &(id, a))| p.aot_mask & (1 << i) == 0 || id.is_some_and(|n| ok(n, a as Ptr)))
}

#[cfg(target_os = "linux")]
fn load(p: &mut ProgState, non_null: bool, len: usize, fill: impl FnOnce(&mut [u8])) -> Native {
    use bpftime_attach_common::elf::Object;
    use bpftime_attach_common::linux::{flush_icache, mprotect, MappedRegion as Map};
    use core::{mem::transmute, slice};
    const RISCV: bool = cfg!(target_arch = "riscv64");
    const VENEER: usize = if RISCV { 24 } else { 16 };
    fn at<const N: usize>(b: &mut [u8], o: usize) -> Option<&mut [u8; N]> {
        b.get_mut(o..)?.first_chunk_mut()
    }
    let slice = |m: &mut Map, n| unsafe { slice::from_raw_parts_mut(m.as_ptr(), n) };

    // Invalidate the entry on failure, but keep the old mapping alive through the copy.
    let _prev = take_map(p);
    let vm = unsafe { p.vm.cast::<Vm>().as_ref() }?;
    return_if!(
        !non_null || !(64..=isize::MAX as usize).contains(&len),
        None
    );
    // Never re-read shared bytes after checking their structure.
    let mut copy_map = Map::writable(len).ok()?;
    let input = slice(&mut copy_map, len);
    fill(input);
    let obj = Object::parse(input)?;

    let mut next = obj.text.len().checked_next_multiple_of(8)?;
    // Validate and apply each relocation just once, including on branch targets.
    let size = next.checked_add(obj.veneers().checked_mul(VENEER)?)?;
    return_if!(size > isize::MAX as usize, None);
    let mut region = Map::writable(size).ok()?;
    // Only this private mapping is writable, and only until publication.
    let bytes = slice(&mut region, size);
    bytes.get_mut(..obj.text.len())?.copy_from_slice(obj.text);
    let mut mask = 0u64;
    let offset = obj.relocate(|off, id, branch| {
        let (slot, addr) = vm.helper(id)?;
        mask |= 1 << slot;
        let mut dest = off;
        if branch {
            let delta = next.checked_sub(off)?;
            if RISCV {
                return_if!(delta >= 0x7fff_f800, None);
                // auipc t0,0; ld t0,16(t0); jr t0; nop; destination
                *at(bytes, next)? = 0x0000_0013_0002_8067_0102_b283_0000_0297u128.to_le_bytes();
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
    })?;
    let start = region.as_ptr();
    // Flush icache and drop write access (PROT_READ | PROT_EXEC) before publication.
    unsafe { flush_icache(start as usize, size) };
    return_if!(unsafe { mprotect(start.cast(), size, 5) } != 0, None);
    let entry = unsafe { transmute::<*mut u8, bpftime_vm::Entry>(start.add(offset)) };
    (p.aot_map, p.aot_len, p.aot_mask) = (region.leak() as Ptr, size, mask);
    Some(entry)
}

fn finish(p: &mut ProgState, entry: Native) -> i32 {
    p.set_native(entry);
    p.loaded = entry.is_some();
    return_if!(p.loaded, 0);
    program_error(p, c"Program %s AOT load failed", -1, false)
}

pub unsafe fn bpftime_rs_prog_aot(p: &mut ProgState, data: Key, len: usize) -> i32 {
    p.reset(true);
    #[cfg(target_os = "linux")]
    let entry = load(p, !data.is_null(), len, |dst| unsafe {
        core::ptr::copy_nonoverlapping(data, dst.as_mut_ptr(), len);
    });
    #[cfg(not(target_os = "linux"))]
    let entry: Native = (data, len, None).2;
    finish(p, entry)
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[test]
fn load_text_and_large_text() {
    use super::vm::{register_helper, rs_prog_init, rs_prog_unload};
    use bpftime_attach_common::elf::Object;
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
    for (s, (name, kind, flags, off, size, link, info, stride)) in elf[240 + 64..]
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(sections)
    {
        s[8..12].copy_from_slice(&flags.to_le_bytes());
        (s[0], s[4], s[24], s[32], s[40], s[44], s[56]) =
            (name, kind, off, size, link, info, stride);
    }
    // bpf_main, helper 14, and R_X86_64_64 for the movabs immediate.
    (elf[104], elf[108], elf[110], elf[120]) = (24, 0x12, 3, 12);
    (elf[128], elf[132]) = (33, 0x10);
    (elf[152], elf[160], elf[164]) = (2, 1, 2);
    elf[64..66].copy_from_slice(&[0x48, 0xb8]); // movabs $helper, %rax
    elf[74..76].copy_from_slice(&[0xff, 0xe0]); // jmp *%rax

    extern "C" fn helper(_: Ptr, n: usize) -> u64 {
        n as u64 + 1
    }
    let run = |bytes: &[u8]| unsafe {
        let mut p: ProgState = core::mem::zeroed();
        rs_prog_init(&mut p, c"ubpf".as_ptr());
        assert_eq!(
            register_helper(&mut p, 14, c"helper".as_ptr(), helper as Ptr),
            0
        );
        assert_eq!(bpftime_rs_prog_aot(&mut p, bytes.as_ptr(), bytes.len()), 0);
        let Some(vm) = p.vm.cast::<Vm>().as_ref() else {
            panic!()
        };
        assert!(signal_safe(&p, vm, |id, f| id == 14 && f == helper as Ptr));
        assert!(!signal_safe(&p, vm, |_, _| false));
        let entry: bpftime_vm::Entry =
            core::mem::transmute(p.native.load(core::sync::atomic::Ordering::Acquire));
        assert_eq!(entry(null_mut(), 41), 42);
        assert!(bpftime_rs_prog_aot(&mut p, bytes.as_ptr(), 1) < 0);
        assert!(p.aot_map.is_null());
        rs_prog_unload(&mut p, true);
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
