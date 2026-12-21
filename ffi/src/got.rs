//! Cold-plane loaded-image enumeration and callback GOT installation.
use super::*;
use core::ffi::c_char;
use engine::elf::{self, Image, Phdr, Segment};
#[repr(C)]
struct Link {
    base: usize,
    name: *const c_char,
    dynamic: *const c_void,
    next: *const Link,
    prev: *const Link,
}
#[repr(C)]
struct Debug {
    version: i32,
    map: *const Link,
    breakpoint: usize,
    state: i32,
}
unsafe extern "C" {
    static _r_debug: Debug;
}
unsafe fn visit(base: usize, headers: &[Phdr], symbol: &[u8]) -> Option<usize> {
    let mut segments = [Segment { address: 0, bytes: &[] }; 32];
    let mut count = 0;
    let mut dynamic = &[][..];
    for p in headers {
        let address = p.address(base)?;
        if p.metadata() {
            let s = segments.get_mut(count)?;
            *s = Segment { address: address as u64, bytes: from_raw_parts(address as *const u8, p.memsz as usize) };
            count += 1;
        }
        if p.kind == 2 {
            dynamic = from_raw_parts(address as *const u8, p.memsz as usize);
        }
    }
    let image = Image { base: base as u64, machine: MACHINE, segments };
    let slot = image.find(dynamic, symbol).ok()?;
    headers.iter().any(|p| p.readable_slot(base, slot)).then_some(slot as usize)
}
/// Exact dlpi_name filter; empty string selects the main executable.
#[no_mangle]
pub unsafe extern "C" fn ih_got_find(module: *const c_char, symbol: *const c_char, out: *mut *mut Pointer) -> i32 {
    if module.is_null() || symbol.is_null() || out.is_null() {
        return -22;
    }
    *out = null_mut();
    let module = CStr::from_ptr(module).to_bytes();
    let symbol = CStr::from_ptr(symbol).to_bytes();
    // Caller serializes dlopen/dlclose. A stable loader list needs no loader lock.
    if ptr::read_volatile(&_r_debug.state) != 0 {
        return -16;
    }
    let mut link = _r_debug.map;
    for _ in 0..1024 {
        let Some(l) = link.as_ref() else { break };
        if l.base != 0 && CStr::from_ptr(l.name).to_bytes() == module {
            let h = from_raw_parts(l.base as *const u8, 64);
            if let Ok((offset, count)) = elf::headers(h) {
                let Some(at) = l.base.checked_add(offset) else {
                    return -34;
                };
                let headers = from_raw_parts(at as *const Phdr, count as usize);
                if let Some(slot) = visit(l.base, headers, symbol) {
                    *out = slot as *mut _;
                    return 0;
                }
            }
        }
        link = l.next;
    }
    -95
}
#[no_mangle]
pub unsafe extern "C" fn ih_got_attach(slot: *mut Pointer, opts: *const Options, out: *mut *mut Site) -> i32 {
    if slot.is_null() || opts.is_null() || out.is_null() || slot as usize & 7 != 0 {
        return -22;
    }
    *out = null_mut();
    if let Err(e) = linux::pointer_perms(slot as usize) {
        return e;
    }
    let target = (*slot.cast::<AtomicPtr<c_void>>()).load(Acquire);
    attach(target as usize, slot as usize, opts, out).unwrap_or_else(|e| e)
}
