// SPDX-License-Identifier: MIT
use super::{log, Addr, Str};
use crate::trampoline::{write_page, COUNT};
use core::{ffi::CStr, ptr, slice};

const SLOT: usize = 16;
const LOW_SIZE: usize = (COUNT * SLOT + 12).next_multiple_of(4096);

extern "C" {
    fn mmap(p: *mut u8, length: usize, prot: i32, flags: i32, fd: i32, off: isize) -> *mut u8;
    fn mprotect(p: *mut u8, length: usize, prot: i32) -> i32;
    fn munmap(p: *mut u8, length: usize) -> i32;
    fn realpath(path: Str, buf: *mut u8) -> Str;
    fn syscall_hooker_asm();
    fn syscall_addr();

    // Only the leading instruction ID is read directly. Query operands and
    // register sets through the decoder API, independent of its detail layout.
    fn _frida_cs_arch_register_x86();
    fn _frida_cs_open(arch: i32, mode: i32, handle: &mut usize) -> i32;
    fn _frida_cs_option(handle: usize, option: i32, value: usize) -> i32;
    fn _frida_cs_malloc(handle: usize) -> *mut u32;
    fn _frida_cs_free(insn: *mut u32, count: usize);
    fn _frida_cs_close(handle: &mut usize) -> i32;
    fn _frida_cs_disasm_iter(
        h: usize,
        code: &mut *mut u8,
        size: &mut usize,
        pc: &mut usize,
        insn: *mut u32,
    ) -> bool;
    fn _frida_cs_insn_name(h: usize, id: u32) -> Str;
    fn _frida_cs_op_index(h: usize, insn: *const u32, kind: u32, index: u32) -> i32;
    fn _frida_cs_insn_group(h: usize, insn: *const u32, group: u32) -> bool;
    fn _frida_cs_regs_access(
        h: usize,
        insn: *const u32,
        reads: &mut [u16; 64],
        nr: &mut u8,
        writes: &mut [u16; 64],
        nw: &mut u8,
    ) -> i32;
}

unsafe fn trampoline() -> Option<usize> {
    // push %rax; movabs $handler, %rax; jmp *%rax
    let mut jump = [0x50u8, 0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xe0];
    jump[3..11].copy_from_slice(&(syscall_hooker_asm as Addr as usize).to_le_bytes());
    let zero = ptr::null_mut();
    if mmap(zero, 4096, 7, 0x32, -1, 0) == zero {
        write_page(zero, &jump);
        if mprotect(zero, 4096, 4) == 0 {
            return Some(0);
        }
        munmap(zero, 4096);
        return None;
    }
    // MAP_FIXED_NOREPLACE: only use free low addresses for immediate slots.
    for addr in (0x10000..0x10000000usize).step_by(0x10000) {
        let p = mmap(addr as *mut u8, LOW_SIZE, 3, 0x100022, -1, 0);
        if p as isize == -1 {
            continue;
        }
        if p as usize != addr {
            // Older kernels may ignore MAP_FIXED_NOREPLACE.
            munmap(p, LOW_SIZE);
            continue;
        }
        let slots = slice::from_raw_parts_mut(p, COUNT * SLOT);
        for (nr, slot) in slots.as_chunks_mut::<SLOT>().0.iter_mut().enumerate() {
            // mov $nr, %eax; push %rax; jmp common
            let delta = (COUNT - nr) * SLOT - 11;
            slot.fill(0x90);
            slot[0] = 0xb8;
            slot[1..5].copy_from_slice(&(nr as u32).to_le_bytes());
            slot[5..7].copy_from_slice(&[0x50, 0xe9]);
            slot[7..11].copy_from_slice(&(delta as u32).to_le_bytes());
        }
        p.add(COUNT * SLOT)
            .copy_from_nonoverlapping(jump.as_ptr().add(1), 12);
        if mprotect(p, LOW_SIZE, 5) == 0 {
            return Some(p as usize);
        }
        munmap(p, LOW_SIZE);
        break;
    }
    None
}

unsafe fn rewrite(h: usize, insn: *mut u32, mut pc: usize, mut len: usize, base: usize) {
    let mut code = pc as *mut u8;
    let mut candidate = None;
    while len != 0 {
        let start = code;
        if !_frida_cs_disasm_iter(h, &mut code, &mut len, &mut pc, insn) {
            break;
        }
        let name = _frida_cs_insn_name(h, *insn);
        if name.is_null() {
            break;
        }
        let op = CStr::from_ptr(name).to_bytes();
        if matches!(op, b"syscall" | b"sysenter") {
            let target = candidate.take();
            if start == syscall_addr as *mut u8 {
                continue;
            }
            if base != 0 {
                let Some((imm, slot)) = target else { continue };
                ptr::write_unaligned(imm, slot);
            }
            start.cast::<u16>().write_unaligned(0xd0ff); // call *%rax
            continue;
        }
        if base == 0 || (candidate.is_none() && op != b"mov") {
            continue;
        }
        let (mut reads, mut writes) = ([0; 64], [0; 64]);
        let (mut nr, mut nw) = (0, 0);
        if _frida_cs_regs_access(h, insn, &mut reads, &mut nr, &mut writes, &mut nw) != 0 {
            candidate = None;
            continue;
        }
        // AH, AL, AX, EAX, RAX or a branch through IRET invalidates the number.
        if reads
            .iter()
            .take(nr as usize)
            .chain(writes.iter().take(nw as usize))
            .any(|r| matches!(r, 1..=3 | 19 | 35))
            || (1..=5).any(|group| _frida_cs_insn_group(h, insn, group))
        {
            candidate = None;
        }
        // MOV into EAX/RAX ends in imm32 (the imm64 form is MOVABS).
        if op == b"mov"
            && nw == 1
            && matches!(writes[0], 19 | 35)
            && _frida_cs_op_index(h, insn, 1, 1) == 0
            && _frida_cs_op_index(h, insn, 2, 1) == 1
            && pc - start as usize >= 5
        {
            let imm = code.sub(4).cast::<u32>();
            let n = imm.read_unaligned() as usize;
            if n < COUNT {
                candidate = u32::try_from(base + n * SLOT).ok().map(|slot| (imm, slot));
            }
        }
    }
}

pub(super) unsafe fn setup(path: Str) -> bool {
    _frida_cs_arch_register_x86();
    let mut h = 0;
    // CS_ARCH_X86, CS_MODE_64
    if _frida_cs_open(3, 8, &mut h) != 0 {
        return false;
    }
    let Some(base) = trampoline() else {
        _frida_cs_close(&mut h);
        return false;
    };
    if base != 0 {
        _frida_cs_option(h, 2, 3); // CS_OPT_DETAIL, CS_OPT_ON
        log(2, b"Using rootless low syscall trampoline");
    } else {
        log(2, b"Page zero setted up..");
    }
    let insn = _frida_cs_malloc(h);
    if insn.is_null() {
        _frida_cs_close(&mut h);
        return false;
    }
    let mut buf = [0; 4096];
    let excluded = if path.is_null() {
        c""
    } else if realpath(path, buf.as_mut_ptr()).is_null() {
        CStr::from_ptr(path)
    } else {
        CStr::from_ptr(buf.as_ptr().cast())
    };
    let own = setup as Addr as usize;
    bpftime_attach_common::read_maps::<8192>(crate::executable::mappings(
        excluded.to_bytes(),
        |lo, hi, perm| {
            if (lo..hi).contains(&own) || (base != 0 && lo < base + LOW_SIZE && hi > base) {
                return;
            }
            let p = lo as *mut u8;
            if mprotect(p, hi - lo, 7) == 0 {
                rewrite(h, insn, lo, hi - lo, base);
                if mprotect(p, hi - lo, perm) != 0 {
                    log(4, b"Failed to restore executable segment permissions");
                }
            } else {
                log(4, b"Skipping syscall rewrite of segment");
            }
        },
    ));
    _frida_cs_free(insn, 1);
    _frida_cs_close(&mut h);
    true
}
