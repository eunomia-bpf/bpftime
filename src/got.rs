//! Cold-plane loaded-image enumeration and callback GOT slot resolution.
use super::*;
use core::ffi::CStr;
use engine::elf::{self, Debug, Image, Link, Phdr, Segment};
use engine::got::*;

unsafe extern "C" {
    static _r_debug: Debug;
}

unsafe fn visit(base: usize, headers: &[Phdr], symbol: &[u8]) -> Option<usize> {
    let (mut segments, mut dynamic) = ([elf::EMPTY_SEGMENT; PHDR_LIMIT], &[][..]);
    for (phdr, segment) in headers.iter().zip(&mut segments) {
        let address = phdr.address(base)?;
        // SAFETY: Loaded ELF program header maps readable segment bytes at `address..address+memsz`.
        let slice = || unsafe { from_raw_parts(address as *const u8, phdr.memsz as usize) };
        if phdr.metadata() {
            *segment = Segment {
                address: address as u64,
                bytes: slice(),
            };
        }
        if phdr.kind == abi::PT_DYNAMIC {
            dynamic = slice();
        }
    }
    let image = Image {
        base: base as u64,
        machine: MACHINE,
        segments,
    };
    let slot = image.find(dynamic, symbol).ok()?;
    elf::loaded_slot(headers, base, slot)
}

pub fn find(module: &[u8], symbol: &[u8]) -> Result<usize> {
    // Caller serializes dlopen/dlclose. A stable loader list needs no loader lock.
    ensure!(
        unsafe { ptr::read_volatile(&_r_debug.state) == 0 },
        abi::EBUSY
    );
    let mut link = unsafe { _r_debug.map } as *const Link;
    for _ in 0..WALK_LIMIT {
        // SAFETY: Link-map nodes remain valid while loader state is quiescent.
        let Some(image) = (unsafe { link.as_ref() }) else {
            break;
        };
        link = image.next as *const Link;
        if image.name == 0 {
            continue;
        }
        let path = unsafe { CStr::from_ptr(image.name as *const _) };
        if module_matches(image.base, path.to_bytes(), module) {
            let hdr = unsafe { from_raw_parts(image.base as *const u8, HEADER_SIZE) };
            if let Ok((off, count)) = elf::headers(hdr) {
                let addr = header_address(image.base, off, count).ok_or(abi::ERANGE)?;
                let headers = unsafe { from_raw_parts(addr as *const Phdr, count as usize) };
                if let Some(slot) = unsafe { visit(image.base, headers, symbol) } {
                    return Ok(slot);
                }
            }
        }
    }
    Err(abi::EOPNOTSUPP)
}
