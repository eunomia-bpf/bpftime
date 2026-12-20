//! Cold-plane loaded-image enumeration and callback GOT installation.
use super::*;
#[repr(C)]
struct Phdr {
    kind: u32,
    flags: u32,
    offset: u64,
    vaddr: u64,
    paddr: u64,
    filesz: u64,
    memsz: u64,
    align: u64,
}
#[repr(C)]
struct Link {
    base: usize,
    name: *const core::ffi::c_char,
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
    let mut segments = [engine::elf::Segment {
        address: 0,
        bytes: &[],
    }; 32];
    let mut count = 0;
    let mut dynamic = &[][..];
    for p in headers {
        let address = base.checked_add(p.vaddr as usize)?;
        address.checked_add(p.memsz as usize)?;
        // Borrow immutable metadata only, never an entire writable data segment.
        if (p.kind == 1 && p.flags & 6 == 4) || p.kind == 0x6474e552 {
            let s = segments.get_mut(count)?;
            *s = engine::elf::Segment {
                address: address as u64,
                bytes: core::slice::from_raw_parts(address as *const u8, p.memsz as usize),
            };
            count += 1;
        }
        if p.kind == 2 {
            dynamic = core::slice::from_raw_parts(address as *const u8, p.memsz as usize);
        }
    }
    let image = engine::elf::Image {
        base: base as u64,
        machine: if cfg!(target_arch = "x86_64") {
            62
        } else {
            183
        },
        segments: segments.get(..count)?,
    };
    let slot = image.find(dynamic, symbol).ok()?;
    for p in headers {
        if p.kind == 1
            && p.flags & 4 != 0
            && engine::got::contains((base as u64).checked_add(p.vaddr)?, p.memsz, slot)
        {
            return Some(slot as usize);
        }
    }
    None
}
/// Exact dlpi_name filter; empty string selects the main executable.
#[no_mangle]
pub unsafe extern "C" fn ih_got_find(
    module: *const core::ffi::c_char,
    symbol: *const core::ffi::c_char,
    out: *mut *mut *mut c_void,
) -> i32 {
    if module.is_null() || symbol.is_null() || out.is_null() {
        return -22;
    }
    *out = core::ptr::null_mut();
    let module = core::ffi::CStr::from_ptr(module).to_bytes();
    let symbol = core::ffi::CStr::from_ptr(symbol).to_bytes();
    // Caller serializes dlopen/dlclose. A stable loader list needs no loader lock.
    if core::ptr::read_volatile(&_r_debug.state) != 0 {
        return -16;
    }
    let mut link = _r_debug.map;
    for _ in 0..1024 {
        if link.is_null() {
            break;
        }
        let l = &*link;
        if l.base != 0 && core::ffi::CStr::from_ptr(l.name).to_bytes() == module {
            let h = core::slice::from_raw_parts(l.base as *const u8, 64);
            if let Ok((offset, count)) = engine::elf::headers(h) {
                let Some(at) = l.base.checked_add(offset) else {
                    return -34;
                };
                let headers = core::slice::from_raw_parts(at as *const Phdr, count as usize);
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
pub unsafe extern "C" fn ih_got_attach(
    slot: *mut *mut c_void,
    opts: *const Options,
    out: *mut *mut Site,
) -> i32 {
    if slot.is_null() || opts.is_null() || out.is_null() || slot as usize & 7 != 0 {
        return -22;
    }
    *out = core::ptr::null_mut();
    if (*opts).flags != 2 {
        return -95;
    }
    if let Err(e) = linux::pointer_perms(slot as usize) {
        return e;
    }
    let target = (*slot.cast::<AtomicPtr<c_void>>()).load(Ordering::Acquire);
    attach(target as usize, slot as usize, opts, out).unwrap_or_else(|e| e)
}
