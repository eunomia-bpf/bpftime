//! Cold-plane loaded-image enumeration and callback GOT installation.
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
    for (p, s) in headers.iter().zip(&mut segments) {
        let address = p.address(base)?;
        if p.metadata() {
            *s = Segment {
                address: address as u64,
                bytes: from_raw_parts(address as *const u8, p.memsz as usize),
            };
        }
        if p.kind == 2 {
            dynamic = from_raw_parts(address as *const u8, p.memsz as usize);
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
    let module = CStr::from_ptr(module).to_bytes();
    let symbol = CStr::from_ptr(symbol).to_bytes();
    // Caller serializes dlopen/dlclose. A stable loader list needs no loader lock.
    if ptr::read_volatile(&_r_debug.state) != 0 {
        return -16;
    }
    let mut link = _r_debug.map as *const Link;
    for _ in 0..WALK_LIMIT {
        let Some(image) = link.as_ref() else { break };
        link = image.next as *const Link;
        if image.name == 0 {
            continue;
        }
        let path = CStr::from_ptr(image.name as *const _);
        if module_matches(image.base, path.to_bytes(), module) {
            let h = from_raw_parts(image.base as *const u8, HEADER_SIZE);
            if let Ok((offset, count)) = elf::headers(h) {
                let Some(at) = header_address(image.base, offset, count) else {
                    return -34;
                };
                let headers = from_raw_parts(at as *const Phdr, count as usize);
                if let Some(slot) = visit(image.base, headers, symbol) {
                    *out = slot as *mut _;
                    return 0;
                }
            }
        }
    }
    -95
}
