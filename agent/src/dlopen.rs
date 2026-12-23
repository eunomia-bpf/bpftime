// SPDX-License-Identifier: MIT
use super::*;
use core::{arch::naked_asm, mem::transmute};

#[cfg(not(test))]
mod startup {
    use super::*;
    type Main = unsafe extern "C" fn(i32, *mut Args, *mut Args) -> i32;
    type Start = unsafe extern "C" fn(Main, i32, *mut Args, Ptr, Ptr, Ptr, Ptr) -> i32;
    static MAIN: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    #[no_mangle]
    unsafe extern "C" fn bpftime_hooked_main(n: i32, v: *mut Args, e: *mut Args) -> i32 {
        start_preload();
        transmute::<Ptr, Main>(MAIN.load(Acquire))(n, v, e)
    }
    #[no_mangle]
    unsafe extern "C" fn __libc_start_main(
        main: Main,
        n: i32,
        v: *mut Args,
        i: Ptr,
        f: Ptr,
        r: Ptr,
        s: Ptr,
    ) -> i32 {
        MAIN.store(main as Ptr, Release);
        let start: Start = transmute(next(c"__libc_start_main"));
        let argv = (n > 0 && !v.is_null() && !(*v).is_null()).then(|| CStr::from_ptr(*v));
        let skip = skip_agent(argv);
        let entry = if skip { main } else { bpftime_hooked_main };
        start(entry, n, v, i, f, r, s)
    }
}

type Open = unsafe extern "C" fn(Args, i32) -> Ptr;
const NOLOAD: i32 = 4;
const MAX: usize = 4096;
type Info = [Ptr; 4];
extern "C" {
    fn dladdr(addr: Ptr, info: &mut Info) -> i32;
    fn dladdr1(addr: Ptr, info: &mut Info, map: &mut Ptr, flag: i32) -> i32;
    fn dlinfo(map: Ptr, request: i32, out: Ptr) -> i32;
    fn dlclose(h: Ptr) -> i32;
    fn dl_iterate_phdr(
        visit: unsafe extern "C" fn(*const Ptr, usize, Ptr) -> i32,
        data: Ptr,
    ) -> i32;
}
pub(super) fn read_exe(buf: &mut [u8]) -> &[u8] {
    let path = c"/proc/self/exe".as_ptr();
    let len = buf.len();
    let n = unsafe { linux!(267, 78, -100isize, path, buf.as_mut_ptr(), len, 0, 0) };
    buf.get(..n as usize).unwrap_or_default()
}

#[forbid(unsafe_code)]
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

// Reject only confirmed ELF mismatches before calling the real loader.
fn wrong_arch(path: &CStr) -> bool {
    let mut elf = [0u8; 64];
    let n = linux::with_file(path, 0x800, |fd| linux::read(fd, &mut elf)).unwrap_or(0);
    #[cfg(target_arch = "x86_64")]
    let machine = 62;
    #[cfg(target_arch = "aarch64")]
    let machine = 183;
    #[cfg(target_arch = "riscv64")]
    let machine = 243;
    n >= 16
        && elf.starts_with(b"\x7fELF")
        && (elf[4] == 1 || n == 64 && u16::from_ne_bytes([elf[18], elf[19]]) != machine)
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
    let info_len = info.len();
    let ptr = info.as_mut_ptr();
    if origin {
        let dir = if bytes(*map.cast::<Args>().add(1)).is_empty() {
            let exe = read_exe(info);
            (exe.len() < MAX).then_some(())?;
            exe.rsplitn(2, |&b| b == b'/').nth(1)?
        } else {
            (dlinfo(map, 6, ptr.cast()) == 0).then_some(())?;
            CStr::from_bytes_until_nul(info).ok()?.to_bytes()
        };
        return expand(name.to_bytes(), dir, path);
    }
    let count = dirs.count as usize;
    (count <= info_len.checked_sub(size_of::<Dirs>())? / size_of::<Entry>()).then_some(())?;
    let header = ptr.cast::<Dirs>();
    let entries = header.add(1).cast::<Entry>();
    header.write(dirs);
    (dlinfo(map, 4, ptr.cast()) == 0).then_some(())?;
    let file = name.to_bytes_with_nul();
    for entry in core::slice::from_raw_parts(entries, count) {
        let dir = bytes(entry.name);
        if entry.name.is_null() || entry.flags & 0x40 != 0 || dir.len() + file.len() >= MAX {
            continue;
        }
        let (prefix, tail) = path.split_at_mut(dir.len());
        prefix.copy_from_slice(dir);
        tail[0] = b'/';
        tail[1..=file.len()].copy_from_slice(file);
        let p = path.as_ptr();
        if linux!(269, 48, -100isize, p, 0, 0, 0, 0) == 0 && !wrong_arch(CStr::from_ptr(p.cast())) {
            return Some(p.cast());
        }
    }
    None
}

unsafe fn open_by_name(open: Open, name: Args, flags: i32, caller: Ptr) -> Ptr {
    if name.is_null() {
        return open(name, flags);
    }
    let filename = CStr::from_ptr(name);
    let file = filename.to_bytes();
    let origin =
        file.windows(7).any(|w| w == b"$ORIGIN") || file.windows(9).any(|w| w == b"${ORIGIN}");
    if !origin {
        if file.contains(&b'/') || flags & NOLOAD != 0 {
            return open(name, flags);
        }
        // Only the loader knows every alias of a loaded object, including DT_SONAME.
        let handle = open(name, flags | NOLOAD);
        if !handle.is_null() {
            return handle;
        }
        // The next loader call replaces the speculative error. Calling dlerror
        // here would format it and set errno to ENOENT.
    }
    let mut map = null_mut();
    let mut dirs = Dirs {
        size: MAX,
        count: 0,
    };
    if dladdr1(caller, &mut [null_mut(); 4], &mut map, 2) == 0
        || map.is_null()
        || !origin
            && (dlinfo(map, 5, (&raw mut dirs).cast()) != 0
                || dirs.size < core::mem::size_of::<Dirs>()
                || dirs.size > isize::MAX as usize - MAX)
    {
        return open(name, flags);
    }
    // Keep both PATH_MAX buffers off the host stack.
    let len = MAX + dirs.size;
    let mem = linux!(9, 222, 0, len, 3, 0x22, -1isize, 0);
    if mem < 0 {
        return open(name, flags);
    }
    let path = core::ptr::NonNull::new(mem as *mut u8)
        .and_then(|p| {
            let buf = core::slice::from_raw_parts_mut(p.as_ptr(), len);
            resolve(map, dirs, buf, filename, origin)
        })
        .unwrap_or(name);
    let h = open(path, flags);
    linux!(11, 215, mem, len, 0, 0, 0, 0);
    h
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
    // ACTIVE survives fork. update_session checks child(pid) before using
    // the inherited context, so this flag need only track whether probes are armed.
    let refresh =
        loader_depth(1) == 0 && !name.is_null() && flags & NOLOAD == 0 && ACTIVE.load(Acquire);
    let mut open = NEXT.load(Acquire);
    if open.is_null() {
        open = next(c"dlopen");
        NEXT.store(open, Release);
    }
    let open = transmute::<Ptr, Option<Open>>(open);
    let h = open.map_or(null_mut(), |f| open_by_name(f, name, flags, caller));
    if refresh && !h.is_null() && !PENDING.load(SeqCst) {
        update_session(LATE, null());
    }
    loader_depth(-1);
    h
}

pub(super) fn resident() -> Ptr {
    unsafe extern "C" fn visit(info: *const Ptr, _: usize, data: Ptr) -> i32 {
        let (own, found) = &mut *data.cast::<(Args, Ptr)>();
        let name = (*info.add(1)).cast();
        let file = bytes(name);
        if file.is_empty() || file == bytes(*own) {
            return 0;
        }
        let h = dlopen(name, NOLOAD | 2);
        if h.is_null() {
            return 0;
        }
        *found = dlsym(h, CONTROL.as_ptr());
        dlclose(h);
        (!found.is_null() && *found != bpftime_agent_control as Ptr).into()
    }
    let mut info = [null_mut(); 4];
    unsafe { dladdr(bpftime_agent_control as Ptr, &mut info) };
    let mut search: (Args, Ptr) = (info[0].cast(), null_mut());
    unsafe { dl_iterate_phdr(visit, (&raw mut search).cast()) };
    search.1
}
