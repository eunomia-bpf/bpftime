//! Cold-plane loaded-image enumeration and callback GOT slot resolution.
use super::*;
use core::ffi::CStr;
use engine::elf::{self, Debug, Image, Link, Phdr, Segment};
use engine::got::*;

unsafe extern "C" {
    static _r_debug: Debug;
}

unsafe fn visit(base: usize, headers: &[Phdr], symbol: &[u8]) -> Option<usize> {
    let mut segments = [elf::EMPTY_SEGMENT; PHDR_LIMIT];
    let mut dynamic = &[][..];
    for (phdr, segment) in headers.iter().zip(&mut segments) {
        let address = phdr.address(base)?;
        if phdr.metadata() {
            // SAFETY: Loaded ELF program header maps readable metadata at `address..address+memsz`.
            let bytes = unsafe { from_raw_parts(address as *const u8, phdr.memsz as usize) };
            *segment = Segment {
                address: address as u64,
                bytes,
            };
        }
        if phdr.kind == abi::PT_DYNAMIC {
            // SAFETY: PT_DYNAMIC segment lies within the mapped image.
            dynamic = unsafe { from_raw_parts(address as *const u8, phdr.memsz as usize) };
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

pub unsafe fn find(module: *const c_char, symbol: *const c_char, out: *mut Slot) -> i32 {
    // SAFETY: Caller guarantees non-null NUL-terminated `module` and `symbol` strings.
    let module = unsafe { CStr::from_ptr(module) }.to_bytes();
    let symbol = unsafe { CStr::from_ptr(symbol) }.to_bytes();
    // Caller serializes dlopen/dlclose. A stable loader list needs no loader lock.
    if unsafe { ptr::read_volatile(&_r_debug.state) != 0 } {
        return abi::EBUSY;
    }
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
            let header_bytes = unsafe { from_raw_parts(image.base as *const u8, HEADER_SIZE) };
            if let Ok((offset, count)) = elf::headers(header_bytes) {
                let Some(phdr_addr) = header_address(image.base, offset, count) else {
                    return abi::ERANGE;
                };
                let headers = unsafe { from_raw_parts(phdr_addr as *const Phdr, count as usize) };
                if let Some(slot) = unsafe { visit(image.base, headers, symbol) } {
                    // SAFETY: Caller supplies a valid writable `out` slot pointer.
                    unsafe { *out = slot as *mut _ };
                    return 0;
                }
            }
        }
    }
    abi::EOPNOTSUPP
}
