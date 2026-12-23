// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use bpftime_attach_common::elf;
use core::{arch::naked_asm, mem::transmute};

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
    #[no_mangle]
    unsafe extern "C" fn __libc_start_main(
        main: Main,
        n: i32,
        v: Argv,
        i: Ptr,
        f: Ptr,
        r: Ptr,
        s: Ptr,
    ) -> i32 {
        MAIN.store(main as Ptr, Release);
        let start: Start = unsafe { transmute(next(c"__libc_start_main")) };
        let argv = (n > 0 && !v.is_null() && !unsafe { (*v).is_null() })
            .then(|| unsafe { CStr::from_ptr(*v) });
        let skip = skip_agent(argv);
        let entry = if skip { main } else { bpftime_hooked_main };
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
    let len = buf.len();
    let n = unsafe { linux!(267, 78, -100isize, path, buf.as_mut_ptr(), len, 0, 0) };
    buf.get(..n as usize).unwrap_or_default()
}

fn expand(mut rest: &[u8], origin: &[u8], path: &mut [u8]) -> Option<Args> {
    let mut used = 0;
    while let Some((byte, tail)) = rest.split_first() {
        let token = rest.strip_prefix(b"${ORIGIN}").or_else(|| {
            rest.strip_prefix(b"$ORIGIN").filter(|r| {
                !r.first()
                    .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
            })
        });
        let part = token.map_or(core::slice::from_ref(byte), |_| origin);
        path.get_mut(used..used + part.len())?.copy_from_slice(part);
        used += part.len();
        rest = token.unwrap_or(tail);
    }
    *path.get_mut(used)? = 0;
    Some(path.as_ptr().cast())
}

fn wrong_arch(path: &CStr) -> bool {
    let mut header = [0u8; 64];
    let n = linux::with_file(path, 0x800, |fd| linux::read(fd, &mut header)).unwrap_or(0);
    header.get(..n).is_some_and(elf::wrong_arch)
}
#[repr(C)]
struct Dirs {
    size: usize,
    count: u32,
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
    let count = dirs.count as usize;
    (count <= info.len().checked_sub(size_of::<Dirs>())? / size_of::<Entry>()).then_some(())?;
    // The mapping is page aligned and the checked header precedes count entries.
    let entries = unsafe {
        let header = ptr.cast::<Dirs>();
        header.write(dirs);
        (dlinfo(map, 4, ptr.cast()) == 0).then_some(())?;
        core::slice::from_raw_parts(header.add(1).cast::<Entry>(), count)
    };
    let file = name.to_bytes_with_nul();
    for entry in entries {
        let dir = unsafe { bytes(entry.name) };
        if entry.name.is_null() || entry.flags & 0x40 != 0 || dir.len() + file.len() >= MAX {
            continue;
        }
        let (prefix, tail) = path.split_at_mut(dir.len());
        prefix.copy_from_slice(dir);
        tail[0] = b'/';
        tail[1..=file.len()].copy_from_slice(file);
        let p = path.as_ptr();
        if unsafe { linux!(269, 48, -100isize, p, 0, 0, 0, 0) } == 0
            && !wrong_arch(CStr::from_bytes_until_nul(path).ok()?)
        {
            return Some(p.cast());
        }
    }
    None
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
    let mut dirs = Dirs {
        size: MAX,
        count: 0,
    };
    if unsafe { dladdr1(caller, &mut elf::DlInfo::default(), &mut map, 2) } == 0
        || map.is_null()
        || !origin
            && (unsafe { dlinfo(map, 5, (&raw mut dirs).cast()) } != 0
                || dirs.size < core::mem::size_of::<Dirs>()
                || dirs.size > isize::MAX as usize - MAX)
    {
        return fallback();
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
    let (_scope, outer) = enter_loader();
    let refresh = outer && !name.is_null() && flags & NOLOAD == 0 && active_here();
    let mut open = NEXT.load(Acquire);
    if open.is_null() {
        open = next(c"dlopen");
        NEXT.store(open, Release);
    }
    let open = some_or_return!(unsafe { transmute::<Ptr, Option<Open>>(open) }, null_mut());
    let h = unsafe { open_by_name(open, name, flags, caller) };
    if refresh && !h.is_null() && !PENDING.load(SeqCst) {
        update_session(LATE, &[]);
    }
    h
}

pub(super) fn resident() -> Ptr {
    unsafe extern "C" fn visit(info: &elf::Module, _: usize, data: Ptr) -> i32 {
        let (own, found) = unsafe { &mut *data.cast::<(Args, Ptr)>() };
        let name = info.name;
        let file = unsafe { bytes(name) };
        return_if!(file.is_empty() || file == unsafe { bytes(*own) }, 0);
        let h = unsafe { linux::DlHandle::from_raw(dlopen(name, NOLOAD | 2)) };
        let Some(h) = h else { return 0 };
        *found = unsafe { dlsym(h.as_raw(), CONTROL.as_ptr()) };
        (!found.is_null() && *found != bpftime_agent_control as Ptr).into()
    }
    let mut info = elf::DlInfo::default();
    unsafe { elf::dladdr(bpftime_agent_control as Ptr, &mut info) };
    let mut search: (Args, Ptr) = (info.file, null_mut());
    unsafe { elf::dl_iterate_phdr(visit, (&raw mut search).cast()) };
    search.1
}
