// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use bpftime_attach_common::elf;
use core::{arch::naked_asm, mem::transmute};

core::arch::global_asm!(".tls_common loader_nesting,4,4", ".hidden loader_nesting");

#[inline(always)]
pub(super) fn with_loader<T>(run: impl FnOnce(bool) -> T) -> T {
    // Static TLS lives for the calling thread. The Cell keeps the guard on that thread.
    let depth = unsafe { &*tls!("loader_nesting", core::cell::Cell<i32>) };
    let old = depth.replace(depth.get().wrapping_add(1));
    let result = run(old == 0);
    depth.set(old);
    result
}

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
        let start: Start = unsafe { transmute(next(c"__libc_start_main")) };
        let argv = (n > 0 && !v.is_null() && !unsafe { (*v).is_null() })
            .then(|| unsafe { CStr::from_ptr(*v) });
        let entry = if skip_agent(argv) {
            m
        } else {
            bpftime_hooked_main
        };
        unsafe { start(entry, n, v, i, f, r, s) }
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
    while let Some((byte, tail)) = rest.split_first() {
        let boundary = |r: &&[u8]| {
            !matches!(
                r.first(),
                Some(b'_' | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z')
            )
        };
        let token = rest
            .strip_prefix(b"${ORIGIN}")
            .or_else(|| rest.strip_prefix(b"$ORIGIN").filter(boundary));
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
    let file = name.to_bytes_with_nul();
    entries.iter().find_map(|entry| {
        return_if!(entry.name.is_null() || entry.flags & 0x40 != 0, None);
        let dir = unsafe { bytes(entry.name) };
        let mut dst = &mut *path;
        for part in [dir, b"/", file] {
            dst.split_off_mut(..part.len())?.copy_from_slice(part);
        }
        let p = CStr::from_bytes_until_nul(path).ok()?;
        return_if!(
            unsafe { linux!(269, 48, -100isize, p.as_ptr(), 0, 0, 0, 0) } != 0,
            None
        );
        let mut h = [0; 64];
        let n = linux::with_file(p, 0x800, |fd| linux::read(fd, &mut h)).unwrap_or(0);
        (!elf::wrong_arch(h.get(..n)?)).then_some(p.as_ptr())
    })
}

unsafe fn open_by_name(open: Open, name: Args, flags: i32, caller: Ptr) -> Ptr {
    let fallback = || unsafe { open(name, flags) };
    return_if!(name.is_null(), fallback());
    let filename = unsafe { CStr::from_ptr(name) };
    let file = filename.to_bytes();
    let origin =
        file.windows(7).any(|w| w == b"$ORIGIN") || file.windows(9).any(|w| w == b"${ORIGIN}");
    if !origin {
        return_if!(file.contains(&b'/') || flags & NOLOAD != 0, fallback());
        // Only the loader knows every alias of a loaded object, including DT_SONAME.
        let handle = unsafe { open(name, flags | NOLOAD) };
        return_if!(!handle.is_null(), handle);
        // The next loader call replaces the speculative error. Calling dlerror
        // here would format it and set errno to ENOENT.
    }
    let mut map = null_mut();
    let mut dirs = Dirs { size: MAX, n: 0 };
    let ok = unsafe { dladdr1(caller, &mut elf::DlInfo::default(), &mut map, 2) };
    return_if!(ok == 0 || map.is_null(), fallback());
    if !origin {
        let rc = unsafe { dlinfo(map, 5, (&raw mut dirs).cast()) };
        let sizes = size_of::<Dirs>()..=isize::MAX as usize - MAX;
        return_if!(rc != 0 || !sizes.contains(&dirs.size), fallback());
    }
    // Keep both PATH_MAX buffers off the host stack.
    let len = MAX + dirs.size;
    let mem = some_or_return!(linux::MappedRegion::writable(len).ok(), fallback());
    // Keep the private mapping alive until the loader consumes the path.
    unsafe {
        let buf = core::slice::from_raw_parts_mut(mem.as_ptr(), len);
        let path = resolve(map, dirs, buf, filename, origin).unwrap_or(name);
        open(path, flags)
    }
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
    with_loader(|outer| {
        let active_here = || ACTIVE.load(Acquire) == getpid();
        let refresh = outer && !name.is_null() && flags & NOLOAD == 0 && active_here();
        let mut open = NEXT.load(Acquire);
        if open.is_null() {
            open = next(c"dlopen");
            NEXT.store(open, Release);
        }
        let open = some_or_return!(unsafe { transmute::<Ptr, Option<Open>>(open) }, null_mut());
        let h = unsafe { open_by_name(open, name, flags, caller) };
        if refresh && !h.is_null() && !PENDING.load(SeqCst) {
            update(pthread_self(), || {
                return_if!(!active_here(), 0);
                bpftime_attach_ctx_attach_uninstantiated(CTX.load(Acquire))
            });
        }
        h
    })
}

pub(super) fn resident() -> Ptr {
    unsafe extern "C" fn visit(info: &elf::Module, _: usize, data: Ptr) -> i32 {
        let (own, found) = unsafe { &mut *data.cast::<(Args, Ptr)>() };
        let name = info.name;
        let file = unsafe { bytes(name) };
        return_if!(file.is_empty() || file == unsafe { bytes(*own) }, 0);
        let handle = unsafe { dlopen(name, NOLOAD | 2) };
        let h = some_or_return!(unsafe { linux::DlHandle::from_raw(handle) }, 0);
        *found = unsafe { dlsym(h.as_raw(), CONTROL.as_ptr()) };
        (!found.is_null() && *found != bpftime_agent_control as Ptr).into()
    }
    let mut info = elf::DlInfo::default();
    unsafe { elf::dladdr(bpftime_agent_control as Ptr, &mut info) };
    let mut search: (Args, Ptr) = (info.file, null_mut());
    unsafe { elf::dl_iterate_phdr(visit, (&raw mut search).cast()) };
    search.1
}
