// SPDX-License-Identifier: MIT
use super::{log, Addr};
use crate::trampoline::COUNT;
use crate::x86_decode::{next_patch, SLOT};
use bpftime_attach_common::linux::{getenv, id, mprotect, write_page, MappedRegion};
use bpftime_runtime::{return_if, some_or_return};
use core::{ffi::CStr, slice};

const PAGE: usize = 4096;
const LOW_SIZE: usize = (COUNT * SLOT + 12).next_multiple_of(PAGE);

extern "C" {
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

// The loader must keep the mappings stable and quiescent during patching.
#[export_name = "_ZN7bpftime20setup_syscall_tracerEv"]
pub(super) unsafe extern "C" fn setup_syscall_tracer() -> bool {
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
        let mut addresses = (0x10000..0x10000000usize).step_by(0x10000);
        let low = addresses.find_map(|addr| exact(addr, LOW_SIZE, 3, 0x100022));
        let page = some_or_return!(low, false);
        // Fresh, private, zero-filled RW mapping. Publish only after both writes.
        fill_slots(unsafe { &mut *page.as_ptr().cast() }, &jump);
        (page, LOW_SIZE, 5, b"Using rootless low syscall trampoline")
    };
    let rc = unsafe { mprotect(map.as_ptr().cast(), len, perm) };
    return_if!(rc != 0, false);
    log(2, message);
    let base = map.leak(); // Rewritten calls need the trampoline for process lifetime.

    // Match AGENT_SO by inode/device id (handles symlinks without realpath) and path.
    let path = unsafe { getenv(c"AGENT_SO".as_ptr()) };
    let excluded = (!path.is_null()).then(|| unsafe { CStr::from_ptr(path) });
    let excluded_bytes = excluded.map_or(&b""[..], CStr::to_bytes);
    let excluded_id = excluded.filter(|p| !p.is_empty()).and_then(id);
    let own = setup_syscall_tracer as Addr as usize;
    let skip = syscall_addr as *const u8;
    let visit = crate::executable::mappings(excluded_bytes, excluded_id, |range, perm| {
        let overlaps = range.start < base + LOW_SIZE && range.end > base;
        return_if!(range.contains(&own) || (base != 0 && overlaps));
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
    bpftime_attach_common::lines::<8192>(bpftime_attach_common::maps::reader(), visit);
    true
}
