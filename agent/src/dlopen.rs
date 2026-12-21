// SPDX-License-Identifier: MIT
use super::*;
use core::{arch::naked_asm, mem::transmute, ptr::copy_nonoverlapping as copy};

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
        let start: Start = transmute(dlsym(usize::MAX as Ptr, c"__libc_start_main".as_ptr()));
        let skip = skip_agent(if n > 0 && !v.is_null() { *v } else { null() });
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
pub(super) unsafe fn read_exe(buf: *mut u8) -> usize {
    let path = c"/proc/self/exe".as_ptr();
    linux!(267, 78, -100isize, path, buf, MAX, 0, 0) as usize
}

unsafe fn expand(map: Ptr, name: Args, path: *mut u8) -> Args {
    let dir = path.add(MAX);
    let origin = if bytes(*map.cast::<Args>().add(1)).is_empty() {
        let n = read_exe(dir);
        if n >= MAX {
            return name;
        }
        let exe = core::slice::from_raw_parts(dir, n);
        let Some(parent) = exe.rsplitn(2, |&b| b == b'/').nth(1) else {
            return name;
        };
        parent
    } else {
        if dlinfo(map, 6, dir.cast()) != 0 {
            return name;
        }
        bytes(dir.cast())
    };
    let mut rest = bytes(name);
    let mut used = 0;
    while let Some((byte, tail)) = rest.split_first() {
        let token = rest.strip_prefix(b"${ORIGIN}").or_else(|| {
            rest.strip_prefix(b"$ORIGIN").filter(|r| {
                !r.first()
                    .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
            })
        });
        let part = token.map_or(core::slice::from_ref(byte), |_| origin);
        if part.len() >= MAX - used {
            return name;
        }
        copy(part.as_ptr(), path.add(used), part.len());
        used += part.len();
        rest = token.unwrap_or(tail);
    }
    path.add(used).write(0);
    path.cast()
}

// Reject only confirmed ELF mismatches before calling the real loader.
unsafe fn wrong_arch(path: Args) -> bool {
    let fd = linux!(257, 56, -100isize, path, 0x80800, 0, 0, 0);
    if fd < 0 {
        return false;
    }
    let mut elf = [0u8; 64];
    let n = linux!(0, 63, fd, elf.as_mut_ptr(), 64, 0, 0, 0);
    linux!(3, 57, fd, 0, 0, 0, 0, 0);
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
unsafe fn search(map: Ptr, dirs: Dirs, buf: *mut u8, name: Args) -> Args {
    let path = buf.add(dirs.size);
    let count = dirs.count as usize;
    buf.cast::<Dirs>().write(dirs);
    if dlinfo(map, 4, buf.cast()) != 0 {
        return name;
    }
    let entries = buf.cast::<Dirs>().add(1).cast::<Entry>();
    let file = CStr::from_ptr(name).to_bytes_with_nul();
    for entry in core::slice::from_raw_parts(entries, count) {
        let dir = bytes(entry.name);
        if entry.name.is_null() || entry.flags & 0x40 != 0 || dir.len() + file.len() >= MAX {
            continue;
        }
        copy(dir.as_ptr(), path, dir.len());
        path.add(dir.len()).write(b'/');
        copy(file.as_ptr(), path.add(dir.len() + 1), file.len());
        if linux!(269, 48, -100isize, path, 0, 0, 0, 0) == 0 && !wrong_arch(path.cast()) {
            return path.cast();
        }
    }
    name
}

unsafe fn open_by_name(open: Open, name: Args, flags: i32, caller: Ptr) -> Ptr {
    let file = bytes(name);
    let origin =
        file.windows(7).any(|w| w == b"$ORIGIN") || file.windows(9).any(|w| w == b"${ORIGIN}");
    if !origin {
        if name.is_null() || file.contains(&b'/') || flags & NOLOAD != 0 {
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
    let buf = mem as *mut u8;
    let path = if origin {
        expand(map, name, buf)
    } else {
        search(map, dirs, buf, name)
    };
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
    let refresh = loader_depth(1) == 0 && !name.is_null() && flags & NOLOAD == 0 && active_here();
    let mut open = NEXT.load(Acquire);
    if open.is_null() {
        open = dlsym(usize::MAX as Ptr, c"dlopen".as_ptr());
        NEXT.store(open, Release);
    }
    let h = if open.is_null() {
        null_mut()
    } else {
        open_by_name(transmute::<Ptr, Open>(open), name, flags, caller)
    };
    if refresh && !h.is_null() && !PENDING.load(SeqCst) {
        update_session(LATE, null());
    }
    loader_depth(-1);
    h
}

pub(super) unsafe fn resident() -> Ptr {
    unsafe extern "C" fn visit(info: *const Ptr, _: usize, data: Ptr) -> i32 {
        let (own, found) = &mut *data.cast::<(Args, Ptr)>();
        let name = (*info.add(1)).cast();
        if bytes(name).is_empty() || bytes(name) == bytes(*own) {
            return 0;
        }
        let h = dlopen(name, NOLOAD | 2);
        if h.is_null() {
            return 0;
        }
        *found = dlsym(h, CONTROL);
        dlclose(h);
        (!found.is_null() && *found != bpftime_agent_control as Ptr).into()
    }
    let mut info = [null_mut(); 4];
    dladdr(bpftime_agent_control as Ptr, &mut info);
    let mut search: (Args, Ptr) = (info[0].cast(), null_mut());
    dl_iterate_phdr(visit, (&raw mut search).cast());
    search.1
}
