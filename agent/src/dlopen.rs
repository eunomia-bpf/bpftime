// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use bpftime_attach_common::{elf, tls};
use core::{arch::naked_asm, mem::transmute};

core::arch::global_asm!(
    r#".pushsection .tbss,"awT",%nobits"#,
    "loader_nesting: .zero 1",
    ".popsection"
);
#[cfg(not(test))]
mod startup {
    use super::*;
    type Argv = *mut Args;
    type Main = unsafe extern "C" fn(i32, Argv, Argv) -> i32;
    type Start = unsafe extern "C" fn(Main, i32, Argv, Ptr, Ptr, Ptr, Ptr) -> i32;
    static MAIN: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    #[no_mangle]
    unsafe extern "C" fn bpftime_hooked_main(n: i32, v: Argv, e: Argv) -> i32 {
        start_preload();
        unsafe { transmute::<Ptr, Main>(MAIN.load(Acquire))(n, v, e) }
    }
    #[export_name = "__libc_start_main"]
    unsafe extern "C" fn start(m: Main, n: i32, v: Argv, i: Ptr, f: Ptr, r: Ptr, s: Ptr) -> i32 {
        MAIN.store(m as Ptr, Release);
        unsafe {
            let start: Start = transmute(next(c"__libc_start_main"));
            let argv = (n > 0 && !v.is_null() && !(*v).is_null()).then(|| CStr::from_ptr(*v));
            let skip = skip_agent(argv);
            start(if skip { m } else { bpftime_hooked_main }, n, v, i, f, r, s)
        }
    }
}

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
    *out.first_mut()? = 0;
    Some(path.as_ptr().cast())
}

#[repr(C)]
struct Dirs {
    size: usize,
    n: u32,
}
#[repr(C)]
struct Entry {
    name: Args,
    flags: u32,
}
// Both path buffers live in a private mapping, off the calling thread's stack.
unsafe fn open_by_name(open: Open, name: Args, flags: i32, caller: Ptr) -> Option<Ptr> {
    return_if!(name.is_null(), None);
    let filename = unsafe { CStr::from_ptr(name) };
    let file = filename.to_bytes();
    let origin =
        file.windows(7).any(|w| w == b"$ORIGIN") || file.windows(9).any(|w| w == b"${ORIGIN}");
    if !origin {
        return_if!(file.contains(&b'/') || flags & NOLOAD != 0, None);
        // Let the loader resolve SONAME aliases. The next open clears a miss without dlerror.
        let handle = unsafe { open(name, flags | NOLOAD) };
        return_if!(!handle.is_null(), Some(handle));
    }
    let (mut map, mut dirs) = (null_mut(), Dirs { size: MAX, n: 0 });
    unsafe {
        dladdr1(caller, &mut elf::DlInfo::default(), &mut map, 2);
        return_if!(map.is_null(), None);
        return_if!(!origin && dlinfo(map, 5, (&raw mut dirs).cast()) != 0, None);
        return_if!(dirs.size > isize::MAX as usize - MAX, None);
        let len = dirs.size + MAX;
        let mem = linux::MappedRegion::writable(len).ok()?;
        let buf = core::slice::from_raw_parts_mut(mem.as_ptr(), len);
        Some(open(resolve(map, dirs, buf, filename, origin)?, flags))
    }
}
unsafe fn resolve(map: Ptr, dirs: Dirs, buf: &mut [u8], name: &CStr, origin: bool) -> Option<Args> {
    let (info, path) = buf.split_at_mut_checked(dirs.size)?;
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
        return expand(name.to_bytes(), dir, path);
    }
    let count = dirs.n as usize;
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
        for part in [unsafe { bytes(entry.name) }, b"/", name.to_bytes_with_nul()] {
            dst.split_off_mut(..part.len())?.copy_from_slice(part);
        }
        let p = CStr::from_bytes_until_nul(path).ok()?;
        let mut h = [0; 64];
        let exists = unsafe { linux!(269, 48, -100isize, p.as_ptr(), 0, 0, 0, 0) };
        return_if!(exists != 0, None);
        let n = linux::with_file(p, 0x800, |fd| linux::read(fd, &mut h)).unwrap_or(0);
        (!elf::wrong_arch(h.get(..n)?)).then_some(p.as_ptr())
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
    // Only the outer loader call retries links. Session ownership excludes reentrant updates.
    let busy = unsafe { &*tls!("loader_nesting", core::cell::Cell<bool>) };
    let outer = !busy.replace(true);
    let active = || matches!(ACTIVE.load(Acquire), pid if pid != 0 && pid == getpid());
    let scan = outer && !name.is_null() && flags & NOLOAD == 0 && active();
    let h = unsafe {
        let open: Option<Open> = transmute(next(c"dlopen"));
        open.map_or(null_mut(), |f| {
            open_by_name(f, name, flags, caller).unwrap_or_else(|| f(name, flags))
        })
    };
    if scan && !h.is_null() && !PENDING.load(Acquire) {
        run(pthread_self(), || {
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
        unsafe {
            return_if!(bytes(info.name).is_empty(), 0);
            let h = linux::DlHandle::from_raw(dlopen(info.name, NOLOAD | 2));
            let h = some_or_return!(h, 0);
            let p = dlsym(h.as_raw(), CONTROL.as_ptr());
            return_if!(p.is_null() || p == bpftime_agent_control as Ptr, 0);
            data.cast::<Ptr>().write(p);
            1
        }
    }
    let mut found: Ptr = null_mut();
    unsafe { elf::dl_iterate_phdr(visit, (&raw mut found).cast()) };
    found
}
