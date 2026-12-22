// SPDX-License-Identifier: MIT
use super::{log, Addr, Str};
use crate::trampoline::{write_page, COUNT};
use crate::x86_decode::{rewrite, SLOT};
use core::{ffi::CStr, ptr, slice};

const LOW_SIZE: usize = (COUNT * SLOT + 12).next_multiple_of(4096);

extern "C" {
    fn mmap(p: *mut u8, length: usize, prot: i32, flags: i32, fd: i32, off: isize) -> *mut u8;
    fn mprotect(p: *mut u8, length: usize, prot: i32) -> i32;
    fn munmap(p: *mut u8, length: usize) -> i32;
    fn realpath(path: Str, buf: *mut u8) -> Str;
    fn syscall_hooker_asm();
    fn syscall_addr();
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

pub(super) unsafe fn setup(path: Str) -> bool {
    let Some(base) = trampoline() else {
        return false;
    };
    if base != 0 {
        log(2, b"Using rootless low syscall trampoline");
    } else {
        log(2, b"Page zero setted up..");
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
                rewrite(p, hi - lo, base, syscall_addr as *const u8);
                if mprotect(p, hi - lo, perm) != 0 {
                    log(4, b"Failed to restore executable segment permissions");
                }
            } else {
                log(4, b"Skipping syscall rewrite of segment");
            }
        },
    ));
    true
}
