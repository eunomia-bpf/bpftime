// SPDX-License-Identifier: MIT
use super::{log, variable, Addr, Str};
use crate::trampoline::{write_page, COUNT};
use crate::x86_decode::{next_patch, SLOT};
use bpftime_attach_common::linux::MappedRegion;
use bpftime_runtime::{return_if, some_or_return};
use core::{ffi::CStr, slice};

const PAGE: usize = 4096;
const LOW_SIZE: usize = (COUNT * SLOT + 12).next_multiple_of(PAGE);

extern "C" {
    fn mprotect(p: *mut u8, length: usize, prot: i32) -> i32;
    fn realpath(path: Str, buf: &mut [u8; 4096]) -> Str;
    fn syscall_hooker_asm();
    fn syscall_addr();
}

fn fill_slots(page: &mut [u8; LOW_SIZE], jump: &[u8; 13]) {
    let (slots, common) = page.split_at_mut(COUNT * SLOT);
    let (slots, _) = slots.as_chunks_mut::<SLOT>();
    for (nr, slot) in slots.iter_mut().enumerate() {
        // mov $nr, %eax; push %rax; jmp common
        let delta = (COUNT - nr) * SLOT - 11;
        slot.fill(0x90);
        slot[0] = 0xb8;
        slot[1..5].copy_from_slice(&(nr as u32).to_le_bytes());
        slot[5..7].copy_from_slice(&[0x50, 0xe9]);
        slot[7..11].copy_from_slice(&(delta as u32).to_le_bytes());
    }
    common[..12].copy_from_slice(&jump[1..]);
}

struct RestoreProtection(*mut u8, usize, i32);

impl Drop for RestoreProtection {
    fn drop(&mut self) {
        if unsafe { mprotect(self.0, self.1, self.2) } != 0 {
            log(4, b"Failed to restore executable segment permissions");
        }
    }
}

// The loader must keep the mappings stable and quiescent during patching.
#[export_name = "_ZN7bpftime20setup_syscall_tracerEv"]
pub(super) unsafe extern "C" fn setup_syscall_tracer() -> bool {
    let path = variable(c"AGENT_SO");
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
            fill_slots(unsafe { &mut *p.cast() }, &jump);
            (5, b"Using rootless low syscall trampoline")
        };
        return_if!(unsafe { mprotect(p, len, perm) } != 0, false);
        log(2, message);
        break map.leak(); // Rewritten calls need the trampoline for process lifetime.
    };
    let mut buf = [0; 4096];
    let excluded = if !path.is_null() && unsafe { realpath(path, &mut buf) }.is_null() {
        path
    } else {
        buf.as_ptr().cast()
    };
    let excluded = unsafe { CStr::from_ptr(excluded) };
    let own = setup_syscall_tracer as Addr as usize;
    let skip = syscall_addr as *const u8;
    let visit = crate::executable::mappings(excluded.to_bytes(), |range, perm| {
        let overlaps = range.start < base + LOW_SIZE && range.end > base;
        return_if!(range.contains(&own) || (base != 0 && overlaps));
        let p = range.start as *mut u8;
        if unsafe { mprotect(p, range.len(), 7) } != 0 {
            return log(4, b"Skipping syscall rewrite of segment");
        }
        let _restore = RestoreProtection(p, range.len(), perm);
        let mut offset = 0;
        let window = |i| unsafe { slice::from_raw_parts(p.add(i), range.len() - i) };
        while let Some((pc, target)) = next_patch(window(offset), base, skip) {
            // The decoder checked both operands within this window.
            unsafe {
                let start = p.add(offset);
                if let Some((imm, slot)) = target {
                    start.add(imm).cast::<u32>().write_unaligned(slot);
                }
                start.add(pc).cast::<u16>().write_unaligned(0xd0ff); // call *%rax
            }
            offset += pc + 2;
        }
    });
    bpftime_attach_common::read_maps::<8192>(visit);
    true
}
