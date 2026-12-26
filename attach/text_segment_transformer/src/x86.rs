// SPDX-License-Identifier: MIT
use super::{agent_so, log, Addr};
use crate::{executable, trampoline::COUNT, x86_decode::*};
use bpftime_attach_common::linux::{mprotect, write_page, MappedRegion};
use bpftime_runtime::{return_if, some_or_return};
use core::slice;

extern "C" {
    fn syscall_hooker_asm();
    fn syscall_addr();
}

fn alloc_trampoline() -> Option<usize> {
    // push %rax; movabs $handler, %rax; jmp *%rax
    let mut jump = [0x50u8, 0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xe0];
    jump[3..11].copy_from_slice(&(syscall_hooker_asm as Addr as usize).to_le_bytes());
    // Older kernels may ignore MAP_FIXED_NOREPLACE.
    let exact = |addr, len, prot, flags| {
        unsafe { MappedRegion::map(addr, len, prot, flags, -1) }
            .filter(|m| m.as_ptr() as usize == addr)
    };
    let (map, len, perm, message): (_, _, _, &[u8]) = if let Some(page) = exact(0, PAGE, 7, 0x32) {
        unsafe { write_page(page.as_ptr(), COUNT, &jump) };
        (page, PAGE, 4, b"Page zero setted up..")
    } else {
        let mut addrs = (0x10000..0x10000000usize).step_by(0x10000);
        let low = addrs.find_map(|addr| exact(addr, LOW_SIZE, 3, 0x100022))?;
        // Fresh, private, zero-filled RW mapping. Publish only after both writes.
        fill_slots(unsafe { &mut *low.as_ptr().cast() }, &jump);
        (low, LOW_SIZE, 5, b"Using rootless low syscall trampoline")
    };
    let rc = unsafe { mprotect(map.as_ptr().cast(), len, perm) };
    return_if!(rc != 0, None);
    log(2, message);
    Some(map.leak()) // Rewritten calls need the trampoline for process lifetime.
}

// The loader must keep the mappings stable and quiescent during patching.
#[export_name = "_ZN7bpftime20setup_syscall_tracerEv"]
pub(super) unsafe extern "C" fn setup_syscall_tracer() -> bool {
    let base = some_or_return!(alloc_trampoline(), false);
    let own = setup_syscall_tracer as Addr as usize;
    let skip = syscall_addr as *const u8;
    executable::scan(agent_so(), |range, perm| {
        let overlaps = base != 0 && range.start < base + LOW_SIZE && range.end > base;
        return_if!(range.contains(&own) || overlaps);
        let p = range.start as *mut u8;
        if unsafe { mprotect(p.cast(), range.len(), 7) } != 0 {
            return log(4, b"Skipping syscall rewrite of segment");
        }
        // End the read borrow before either store. Only the decoded operands
        // may be modified, never claim exclusive access to the entire segment.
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
        if unsafe { mprotect(p.cast(), range.len(), perm) } != 0 {
            log(4, b"Failed to restore executable segment permissions");
        }
    });
    true
}
