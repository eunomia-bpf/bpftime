// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use bpftime_attach_common::{elf, tls};
use core::{arch::naked_asm, mem::transmute};

core::arch::global_asm!(
    r#".pushsection .tbss,"awT",%nobits"#,
    ".globl loader_nesting",
    ".hidden loader_nesting",
    "loader_nesting: .zero 1",
    ".popsection"
);

#[cfg(not(test))]
bpftime_attach_common::preload_main!(dlsym, main = MAIN, skip_agent, start_preload());

type Open = unsafe extern "C" fn(Args, i32) -> Ptr;
const NOLOAD: i32 = 4;
const MAX: usize = 4096;
extern "C" {
    fn dladdr1(addr: Ptr, info: &mut elf::DlInfo, map: &mut Ptr, flag: i32) -> i32;
    fn dlinfo(map: Ptr, request: i32, out: Ptr) -> i32;
}

pub(super) fn read_exe(buf: &mut [u8]) -> &[u8] {
    let path = c"/proc/self/exe".as_ptr();
    let n = unsafe { linux!(267, 78, -100isize, path, buf.as_mut_ptr(), buf.len(), 0, 0) };
    buf.get(..n as usize).unwrap_or_default()
}

// The input includes the terminating NUL, which is copied like any other byte.
fn expand(mut rest: &[u8], origin: &[u8], path: &mut [u8]) -> Option<Args> {
    let mut out = &mut *path;
    let ident = |b: &u8| b.is_ascii_alphanumeric() || *b == b'_';
    while let Some((byte, tail)) = rest.split_first() {
        let plain = rest.strip_prefix(b"$ORIGIN");
        let plain = plain.filter(|r| !r.first().is_some_and(ident));
        let token = plain.or_else(|| rest.strip_prefix(b"${ORIGIN}"));
        let part = token.map_or(core::slice::from_ref(byte), |_| origin);
        out.split_off_mut(..part.len())?.copy_from_slice(part);
        rest = token.unwrap_or(tail);
    }
    Some(path.as_ptr().cast())
}

#[repr(C)]
#[derive(Default)]
struct Dirs {
    size: usize,
    count: u32,
}

#[repr(C)]
struct Entry {
    name: Args,
    flags: u32,
}

// Both path buffers live in a private mapping, off the calling thread's stack.
unsafe fn open_by_name(open: Open, name: Args, flags: i32, caller: Ptr) -> Option<Ptr> {
    return_if!(name.is_null(), None);
    let file = unsafe { CStr::from_ptr(name) }.to_bytes_with_nul();
    let origin =
        file.windows(7).any(|w| w == b"$ORIGIN") || file.windows(9).any(|w| w == b"${ORIGIN}");
    if !origin {
        return_if!(file.contains(&b'/') || flags & NOLOAD != 0, None);
        // Only the loader knows all aliases of a loaded object, including DT_SONAME.
        // The next open clears a miss. Calling dlerror here would change errno.
        let handle = unsafe { open(name, flags | NOLOAD) };
        return_if!(!handle.is_null(), Some(handle));
    }
    let mut map = null_mut();
    unsafe { dladdr1(caller, &mut elf::DlInfo::default(), &mut map, 2) };
    return_if!(map.is_null(), None);

    // RTLD_DI_SERINFOSIZE supplies both the storage size and entry count.
    let mut dirs = Dirs::default();
    if !origin {
        (unsafe { dlinfo(map, 5, (&raw mut dirs).cast()) } == 0).then_some(())?;
    }

    // Keep the private mapping alive until the loader consumes the path.
    let size = if origin { MAX } else { dirs.size };
    return_if!(size > isize::MAX as usize - MAX, None);
    let len = size + MAX;
    let mem = linux::MappedRegion::writable(len).ok()?;
    let buf = unsafe { core::slice::from_raw_parts_mut(mem.as_ptr(), len) };
    let (info, path) = buf.split_at_mut(size);
    let ptr = info.as_mut_ptr();
    if origin {
        let dir = if unsafe { bytes(*map.cast::<Args>().add(1)) }.is_empty() {
            let exe = read_exe(info);
            (exe.len() < MAX).then_some(())?;
            exe.rsplitn(2, |&b| b == b'/').nth(1)?
        } else {
            (unsafe { dlinfo(map, 6, ptr.cast()) } == 0).then_some(())?;
            CStr::from_bytes_until_nul(info).ok()?.to_bytes()
        };
        let expanded = expand(file, dir, path)?;
        return Some(unsafe { open(expanded, flags) });
    }

    let count = dirs.count as usize;
    (count <= info.len().checked_sub(size_of::<Dirs>())? / size_of::<Entry>()).then_some(())?;
    // The mapping is page aligned and the checked header precedes count entries.
    let entries = unsafe {
        let header = ptr.cast::<Dirs>();
        header.write(dirs);
        (dlinfo(map, 4, ptr.cast()) == 0).then_some(())?;
        core::slice::from_raw_parts(header.add(1).cast::<Entry>(), count)
    };

    entries.iter().find_map(|entry| {
        return_if!(entry.name.is_null() || entry.flags & 0x40 != 0, None);
        let mut dst = &mut *path;
        for part in [unsafe { bytes(entry.name) }, b"/", file] {
            dst.split_off_mut(..part.len())?.copy_from_slice(part);
        }
        let p = CStr::from_bytes_until_nul(path).ok()?;
        let mut header = [0; 64];
        let exists = unsafe { linux!(269, 48, -100isize, p.as_ptr(), 0, 0, 0, 0) };
        return_if!(exists != 0, None);
        let n = linux::with_file(p, 0x800, |fd| linux::read(fd, &mut header)).unwrap_or(0);
        return_if!(elf::wrong_arch(header.get(..n)?), None);
        Some(unsafe { open(p.as_ptr(), flags) })
    })
}

// Capture the original caller before a prologue can change its return address.
#[unsafe(naked)]
#[cfg_attr(not(test), no_mangle)]
unsafe extern "C" fn dlopen(_: Args, _: i32) -> Ptr {
    #[cfg(target_arch = "x86_64")]
    naked_asm!("mov rdx, [rsp]", "jmp {}", sym intercept);
    #[cfg(target_arch = "aarch64")]
    naked_asm!("mov x2, x30", "b {}", sym intercept);
    #[cfg(target_arch = "riscv64")]
    naked_asm!("mv a2, ra", "tail {}", sym intercept);
}

unsafe extern "C" fn intercept(name: Args, flags: i32, caller: Ptr) -> Ptr {
    static NEXT: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    let mut open = NEXT.load(Acquire);
    if open.is_null() {
        open = next(c"dlopen");
        NEXT.store(open, Release);
    }
    let open = some_or_return!(unsafe { transmute::<Ptr, Option<Open>>(open) }, null_mut());

    // Static TLS keeps nested loader calls on this thread out of the retry path.
    let busy = unsafe { &*tls!("loader_nesting", core::cell::Cell<bool>) };
    let outer = !busy.replace(true);
    let active = || matches!(ACTIVE.load(Acquire), pid if pid != 0 && pid == getpid());
    let scan = outer && !name.is_null() && flags & NOLOAD == 0 && active();
    let h = unsafe { open_by_name(open, name, flags, caller) }
        .unwrap_or_else(|| unsafe { open(name, flags) });
    if scan && !h.is_null() && !PENDING.load(Acquire) {
        run(UPDATING, || {
            return_if!(!active(), 0);
            bpftime_attach_ctx_attach_uninstantiated(CTX.load(Acquire))
        });
    }
    busy.set(!outer);
    h
}

pub(super) fn resident() -> Ptr {
    unsafe extern "C" fn visit(info: &elf::Module, _: usize, data: Ptr) -> i32 {
        // RTLD_NOLOAD takes a temporary reference, including for local objects.
        return_if!(unsafe { bytes(info.name) }.is_empty(), 0);
        let handle = unsafe { linux::DlHandle::from_raw(dlopen(info.name, NOLOAD | 2)) };
        let handle = some_or_return!(handle, 0);
        let found = unsafe { &mut *data.cast::<Ptr>() };
        *found = unsafe { dlsym(handle.as_raw(), CONTROL.as_ptr()) };
        (!found.is_null() && *found != bpftime_agent_control as Ptr).into()
    }
    let mut found: Ptr = null_mut();
    unsafe { elf::dl_iterate_phdr(visit, (&raw mut found).cast()) };
    found
}
