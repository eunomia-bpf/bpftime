// SPDX-License-Identifier: MIT
use super::{getenv, log, Addr, Str};
use crate::trampoline::{write_page, COUNT};
use crate::x86_decode::{next_patch, SLOT};
use bpftime_attach_common::linux::MappedRegion;
use bpftime_runtime::{return_if, some_or_return};
use core::{ffi::CStr, ops::Range, slice};

const PAGE: usize = 4096;
const LOW_SIZE: usize = (COUNT * SLOT + 12).next_multiple_of(PAGE);

extern "C" {
    fn mprotect(p: *mut u8, length: usize, prot: i32) -> i32;
    fn realpath(path: Str, buf: *mut u8) -> Str;
    fn syscall_hooker_asm();
    fn syscall_addr();
}

fn fill_slots(slots: &mut [[u8; SLOT]; COUNT]) {
    for (nr, slot) in slots.iter_mut().enumerate() {
        // mov $nr, %eax; push %rax; jmp common
        let delta = (COUNT - nr) * SLOT - 11;
        slot.fill(0x90);
        slot[0] = 0xb8;
        slot[1..5].copy_from_slice(&(nr as u32).to_le_bytes());
        slot[5..7].copy_from_slice(&[0x50, 0xe9]);
        slot[7..11].copy_from_slice(&(delta as u32).to_le_bytes());
    }
}

fn excluded_mapping(range: &Range<usize>, own: usize, base: usize) -> bool {
    let overlaps = range.start < base + LOW_SIZE && range.end > base;
    range.contains(&own) || (base != 0 && overlaps)
}

// The loader must keep the mappings stable and quiescent during patching.
#[export_name = "_ZN7bpftime20setup_syscall_tracerEv"]
pub(super) unsafe extern "C" fn setup_syscall_tracer() -> bool {
    let path = unsafe { getenv(c"AGENT_SO".as_ptr()) };
    // push %rax; movabs $handler, %rax; jmp *%rax
    let mut jump = [0x50u8, 0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xe0];
    jump[3..11].copy_from_slice(&(syscall_hooker_asm as Addr as usize).to_le_bytes());
    let mut addresses = (0..0x10000000usize).step_by(0x10000);
    let base = loop {
        let addr = some_or_return!(addresses.next(), false);
        let (len, prot, flags) = if addr == 0 {
            (PAGE, 7, 0x32)
        } else {
            (LOW_SIZE, 3, 0x100022)
        };
        // Older kernels may ignore MAP_FIXED_NOREPLACE.
        let Some(map) = unsafe { MappedRegion::map(addr, len, prot, flags, -1) }
            .filter(|m| m.as_ptr() as usize == addr)
        else {
            continue;
        };
        let p = map.as_ptr();
        let (perm, message): (_, &[u8]) = if addr == 0 {
            unsafe { write_page(p, &jump) };
            (4, b"Page zero setted up..")
        } else {
            // Fresh, private, zero-filled RW mapping. Publish only after both writes.
            fill_slots(unsafe { &mut *p.cast() });
            unsafe {
                p.add(COUNT * SLOT)
                    .copy_from_nonoverlapping(jump.as_ptr().add(1), 12)
            };
            (5, b"Using rootless low syscall trampoline")
        };
        if unsafe { mprotect(p, len, perm) } != 0 {
            return false;
        }
        log(2, message);
        break map.leak(); // Rewritten calls need the trampoline for process lifetime.
    };
    let mut buf = [0; 4096];
    let excluded = if !path.is_null() && unsafe { realpath(path, buf.as_mut_ptr()) }.is_null() {
        unsafe { CStr::from_ptr(path) }
    } else {
        unsafe { CStr::from_ptr(buf.as_ptr().cast()) }
    };
    let own = setup_syscall_tracer as Addr as usize;
    let skip = syscall_addr as *const u8;
    let visit = crate::executable::mappings(excluded.to_bytes(), |range, perm| {
        return_if!(excluded_mapping(&range, own, base));
        let p = range.start as *mut u8;
        if unsafe { mprotect(p, range.len(), 7) } != 0 {
            return log(4, b"Skipping syscall rewrite of segment");
        }
        let mut offset = 0;
        let window = |i| unsafe { slice::from_raw_parts(p.add(i), range.len() - i) };
        while let Some((pc, target)) = next_patch(window(offset), base, skip) {
            if let Some((imm, slot)) = target {
                unsafe { p.add(offset + imm).cast::<u32>().write_unaligned(slot) };
            }
            unsafe { p.add(offset + pc).cast::<u16>().write_unaligned(0xd0ff) }; // call *%rax
            offset += pc + 2;
        }
        if unsafe { mprotect(p, range.len(), perm) } != 0 {
            log(4, b"Failed to restore executable segment permissions");
        }
    });
    bpftime_attach_common::read_maps::<8192>(visit);
    true
}
