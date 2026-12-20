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
struct Info {
    base: usize,
    name: *const core::ffi::c_char,
    phdr: *const Phdr,
    count: u16,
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
struct Search<'a> {
    module: &'a [u8],
    symbol: &'a [u8],
    slot: usize,
}
unsafe extern "C" fn visit(info: *const Info, size: usize, data: *mut c_void) -> i32 {
    if size < core::mem::size_of::<Info>() {
        return 0;
    }
    let i = &*info;
    let q = &mut *(data as *mut Search<'_>);
    let name = core::ffi::CStr::from_ptr(i.name).to_bytes();
    if name != q.module {
        return 0;
    }
    let mut segments = [engine::elf::Segment {
        address: 0,
        bytes: &[],
    }; 32];
    let mut count = 0;
    let mut dynamic = &[][..];
    for p in core::slice::from_raw_parts(i.phdr, i.count as usize) {
        let Some(address) = i.base.checked_add(p.vaddr as usize) else {
            return 0;
        };
        // Borrow immutable metadata only, never an entire writable data segment.
        if (p.kind == 1 && p.flags & 6 == 4) || p.kind == 0x6474e552 {
            let Some(s) = segments.get_mut(count) else {
                return 0;
            };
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
        base: i.base as u64,
        machine: if cfg!(target_arch = "x86_64") {
            62
        } else {
            183
        },
        segments: match segments.get(..count) {
            Some(s) => s,
            None => return 0,
        },
    };
    if let Ok(slot) = image.find(dynamic, q.symbol) {
        if core::slice::from_raw_parts(i.phdr, i.count as usize)
            .iter()
            .any(|p| {
                p.kind == 1
                    && p.flags & 4 != 0
                    && slot >= (i.base as u64).saturating_add(p.vaddr)
                    && slot.checked_add(8).is_some_and(|v| {
                        v <= (i.base as u64)
                            .saturating_add(p.vaddr)
                            .saturating_add(p.memsz)
                    })
            })
        {
            q.slot = slot as usize;
            return 1;
        }
    }
    0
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
    let mut q = Search {
        module: core::ffi::CStr::from_ptr(module).to_bytes(),
        symbol: core::ffi::CStr::from_ptr(symbol).to_bytes(),
        slot: 0,
    };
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
        if l.base != 0 {
            let h = core::slice::from_raw_parts(l.base as *const u8, 64);
            if let Ok((offset, count)) = engine::elf::headers(h) {
                let i = Info {
                    base: l.base,
                    name: l.name,
                    phdr: (l.base + offset) as *const Phdr,
                    count,
                };
                if visit(
                    &i,
                    core::mem::size_of::<Info>(),
                    &mut q as *mut Search<'_> as *mut c_void,
                ) != 0
                {
                    break;
                }
            }
        }
        link = l.next;
    }
    if q.slot == 0 {
        return -95;
    }
    *out = q.slot as *mut *mut c_void;
    0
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
    for p in &SITES {
        let s = p.load(Ordering::Acquire);
        if !s.is_null() && (*s).got_slot == slot as usize {
            return -17;
        }
    }
    let Some(registry) = SITES.iter().find(|p| p.load(Ordering::Acquire).is_null()) else {
        return -28;
    };
    // Validate mapping and expected value before dereferencing the caller's slot.
    let mut maps = [0u8; 65536];
    let n = match linux::maps(&mut maps) {
        Ok(n) => n,
        Err(e) => return e,
    };
    if !match maps.get(..n) {
        Some(s) => s,
        None => return -28,
    }
    .split(|b| *b == b'\n')
    .filter_map(linux::region)
    .any(|(a, b, p)| slot as usize >= a && (slot as usize).saturating_add(8) <= b && p & 5 == 1)
    {
        return -95;
    }
    let target = (*(slot as *const AtomicPtr<c_void>)).load(Ordering::Acquire);
    let s = match prepare(target as usize, &*opts, slot as usize) {
        Ok(s) => s,
        Err(e) => return e,
    };
    registry.store(s, Ordering::Release);
    (*s).enabled.store(1, Ordering::Release);
    let rc = ih_pointer_replace(slot, target, (*s).code as *mut c_void);
    if rc < 0
        && (*(slot as *const AtomicPtr<c_void>)).load(Ordering::Acquire) != (*s).code as *mut c_void
    {
        registry.store(core::ptr::null_mut(), Ordering::Release);
        release(s);
    } else {
        *out = s;
    }
    rc
}
pub(super) unsafe fn synthesize(s: &mut Site) -> Result<(), i32> {
    let machine = if cfg!(target_arch = "x86_64") {
        62
    } else {
        183
    };
    let b = engine::thunk::build(
        machine,
        s.code as u64,
        s as *mut Site as u64,
        ih_entry as *const () as u64,
        s.target as u64,
    )
    .map_err(|e| e as i32)?;
    let emitted = core::slice::from_raw_parts_mut(s.code as *mut u8, 80);
    engine::write(emitted, 0, &b).map_err(|e| e as i32)?;
    engine::thunk::validate(
        machine,
        s.code as u64,
        s as *mut Site as u64,
        ih_entry as *const () as u64,
        s.target as u64,
        emitted,
    )
    .map_err(|e| e as i32)?;
    s.original = if machine == 62 { s.target } else { s.code + 64 };
    Ok(())
}
