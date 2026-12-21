#![no_std]
#![allow(clippy::missing_safety_doc)]
use core::{
    arch::global_asm,
    cell::UnsafeCell,
    ffi::c_void,
    sync::atomic::{AtomicPtr, AtomicUsize, Ordering},
};
use engine::{
    layout,
    lifecycle::{transition, Event, State},
    maps, patch, registry,
};
use inline_hook_core as engine;
mod got;
mod linux;
#[cfg(target_arch = "x86_64")]
global_asm!(include_str!("x86_64.S"));
#[cfg(target_arch = "aarch64")]
global_asm!(include_str!("aarch64.S"));
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe extern "C" {
        fn ih_unreachable_panic() -> !;
    }
    unsafe { ih_unreachable_panic() }
}
/// Portable callback view. Registers are observational; only override_value is writable.
#[repr(C)]
pub struct Context {
    pub args: [u64; 8],
    pub retval: u64,
    pub sp: u64,
    pub ip: u64,
    pub flags: u64,
    pub override_value: u64,
    pub overridden: u64,
    pub gpr: [u64; 32],
}
pub type Callback = unsafe extern "C" fn(*mut Context, *mut c_void);
#[repr(C)]
pub struct Options {
    pub entry: Option<Callback>,
    pub leave: Option<Callback>,
    pub replace: Option<Callback>,
    pub user: *mut c_void,
    pub flags: u64,
}
#[repr(C)]
pub struct Site {
    enabled: AtomicUsize,
    active: AtomicUsize,
    target: usize,
    code: usize,
    page: usize,
    original: usize,
    got_slot: usize,
    pac: bool,
    live: bool,
    hotpatch: bool,
    mode: u64,
    entry: Option<Callback>,
    leave: Option<Callback>,
    replace: Option<Callback>,
    user: *mut c_void,
    patch: Option<patch::Patch>,
}
#[cfg(target_arch = "x86_64")]
const _: () = assert!(core::mem::offset_of!(Site, original) == 40);
const _: () = assert!(core::mem::size_of::<Tls>() == 1552);
#[repr(C)]
struct Frame {
    site: *mut Site,
    ret: usize,
    sp: usize,
}
#[repr(C)]
struct Tls {
    guard: AtomicUsize,
    depth: AtomicUsize,
    frames: UnsafeCell<[Frame; 64]>,
}
#[link(name = "c")]
unsafe extern "C" {
    fn ih_tls_address() -> *mut c_void;
    fn ih_entry();
    fn ih_return();
    fn ih_override();
    fn ih_fast_entry();
    fn ih_fast_return();
    fn ih_int_entry();
    fn ih_int_return();
    fn ih_fast_override();
}
#[cfg(target_arch = "x86_64")]
#[no_mangle]
static IH_XSAVE_MASK: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
#[cfg(target_arch = "x86_64")]
unsafe fn initialize_vectors() {
    let c = core::arch::x86_64::__cpuid(1);
    let mut mask = 0;
    if c.ecx & (1 << 27) != 0 {
        mask = core::arch::x86_64::_xgetbv(0) as u32 & 0xe7;
    }
    IH_XSAVE_MASK.store(mask, Ordering::Relaxed);
}
// Only serialized control calls access the registry. Dispatch sees immutable site data
// and atomics, never the registry or the external generation token.
static mut SITES: registry::Registry = registry::INITIAL;
unsafe fn slots() -> &'static mut registry::Registry {
    let ptr = &raw mut SITES;
    &mut *ptr
}
unsafe fn find(handle: *mut Site) -> Result<&'static Site, i32> {
    let (_, e) = slots().find(handle as usize).map_err(|e| e as i32)?;
    Ok(&*(e.site as *const Site))
}
#[no_mangle]
pub unsafe extern "C" fn ih_attach(
    target: *mut c_void,
    opts: *const Options,
    out: *mut *mut Site,
) -> i32 {
    attach(target as usize, 0, opts, out).unwrap_or_else(|e| e)
}
unsafe fn attach(
    target: usize,
    got: usize,
    opts: *const Options,
    out: *mut *mut Site,
) -> Result<i32, i32> {
    if target == 0 || opts.is_null() || out.is_null() {
        return Err(-22);
    }
    *out = core::ptr::null_mut();
    let o = &*opts;
    let mode = engine::thunk::mode(o.flags).map_err(|e| e as i32)?;
    let policy = o.flags & 7;
    if policy != 2 && (got != 0 || !(policy == 1 || cfg!(target_arch = "x86_64") && policy == 6)) {
        return Err(-95);
    }
    let slots = slots();
    slots.plan(target, got).map_err(|e| e as i32)?;
    let site = prepare(target, o, got, mode)?;
    let id = match slots.reserve(site as usize, target, got) {
        Ok(id) => id,
        Err(e) => {
            release(site);
            return Err(e as i32);
        }
    };
    let s = &*site;
    let enabled = transition(State::Prepared, Event::Publish).map_err(|e| e as i32)?;
    let (rc, installed) = if got != 0 {
        s.enabled.store(enabled as usize, Ordering::Release);
        let rc = swap(s, false);
        (
            rc,
            rc >= 0 || (*(got as *const AtomicUsize)).load(Ordering::Acquire) == s.code,
        )
    } else {
        match change(s, false) {
            Ok(rc) => {
                s.enabled.store(
                    if rc < 0 { State::Disabled } else { enabled } as usize,
                    Ordering::Release,
                );
                (rc, true)
            }
            Err(e) => (e, false),
        }
    };
    if installed {
        *out = id as *mut Site
    } else {
        slots.take(id).map_err(|e| e as i32)?;
        release(site)
    }
    Ok(rc)
}
unsafe fn toggle(handle: *mut Site, event: Event) -> Result<(), i32> {
    let s = find(handle)?;
    let next = engine::lifecycle::decode(s.enabled.load(Ordering::Acquire))
        .and_then(|v| transition(v, event))
        .map_err(|e| e as i32)?;
    s.enabled.store(next as usize, Ordering::Release);
    Ok(())
}
#[no_mangle]
pub unsafe extern "C" fn ih_detach(handle: *mut Site) -> i32 {
    toggle(handle, Event::Disable).err().unwrap_or(0)
}
#[no_mangle]
pub unsafe extern "C" fn ih_enable(handle: *mut Site) -> i32 {
    toggle(handle, Event::Enable).err().unwrap_or(0)
}
unsafe fn swap(s: &Site, restore: bool) -> i32 {
    let (from, to) = engine::got::exchange(s.target, s.code, restore);
    ih_pointer_replace(s.got_slot as *mut _, from as *mut _, to as *mut _)
}
// Err means no code was changed. Ok retains the result of restoring RX.
#[inline(always)]
unsafe fn change(s: &Site, restore: bool) -> Result<i32, i32> {
    let p = s.patch.as_ref().ok_or(-22)?;
    let (start, len) = layout::pages(p.at, p.len, s.page).map_err(|e| e as i32)?;
    let bytes = p.saved.get(..p.len).ok_or(-22)?;
    let rc = linux::protect(start, len, if !restore && s.live { 7 } else { 3 });
    if rc < 0 {
        return Err(rc);
    }
    if restore {
        // Volatile stores avoid calling a host memcpy on the page being patched.
        for (i, v) in bytes.iter().enumerate() {
            core::ptr::write_volatile((p.at + i) as *mut u8, *v)
        }
    } else {
        patch(s, p)
    }
    linux::flush(p.at, p.at + p.len);
    Ok(linux::protect(start, len, 5))
}
#[no_mangle]
pub unsafe extern "C" fn ih_reclaim_quiescent(handle: *mut Site) -> i32 {
    reclaim(handle).err().unwrap_or(0)
}
unsafe fn reclaim(handle: *mut Site) -> Result<(), i32> {
    let s = find(handle)?;
    let event = Event::Reclaim {
        quiescent: true,
        active: s.active.load(Ordering::Acquire),
    };
    let next = engine::lifecycle::decode(s.enabled.load(Ordering::Acquire))
        .and_then(|v| transition(v, event))
        .map_err(|_| -16)?;
    let rc = if s.got_slot != 0 {
        swap(s, true)
    } else {
        change(s, true)?
    };
    if rc < 0 {
        return Err(rc);
    }
    let site = slots().take(handle as usize).map_err(|e| e as i32)?;
    s.enabled.store(next as usize, Ordering::Release);
    release(site as *mut Site);
    Ok(())
}
unsafe fn release(s: *mut Site) {
    let (code, page) = ((*s).code, (*s).page);
    linux::unmap(code, page);
    linux::unmap(s as usize, page);
}
unsafe fn prepare(
    target: usize,
    o: &Options,
    got_slot: usize,
    mode: u64,
) -> Result<*mut Site, i32> {
    #[cfg(target_arch = "x86_64")]
    initialize_vectors();
    #[cfg(target_arch = "x86_64")]
    if o.leave.is_some() {
        let mut status = 0usize;
        let rc = linux::syscall(
            158,
            [0x5005, &mut status as *mut usize as usize, 0, 0, 0, 0],
        );
        if rc == 0 && status & 1 != 0 {
            return Err(-95);
        }
        if rc < 0 && rc != -22 && rc != -38 {
            return Err(rc as i32);
        }
    }
    let mut maps = [0u8; 65536];
    let n = linux::maps(&mut maps)?;
    let lines = maps.get(..n).ok_or(-28)?;
    let pad = if o.flags & 7 == 6 { 5 } else { 0 };
    let start = target.checked_sub(pad).ok_or(-95)?;
    if maps::lookup(lines, start, if got_slot == 0 { 32 + pad } else { 1 }) != Ok(5) {
        return Err(-95);
    }
    let page = page_size()?;
    let code = linux::near(lines, start, page)?;
    let data = match linux::map(0, page, false) {
        Ok(p) => p,
        Err(e) => {
            linux::unmap(code, page);
            return Err(e);
        }
    };
    let s = data as *mut Site;
    core::ptr::write(
        s,
        Site {
            enabled: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            target,
            patch: None,
            code,
            original: code
                + if cfg!(target_arch = "x86_64") {
                    116
                } else {
                    64
                },
            page,
            entry: o.entry,
            leave: o.leave,
            replace: o.replace,
            user: o.user,
            pac: false,
            live: o.flags & 2 != 0,
            hotpatch: o.flags & 7 == 6,
            got_slot,
            mode,
        },
    );
    if let Err(e) = synthesize(&mut *s) {
        release(s);
        return Err(e);
    }
    let rc = linux::protect(code, page, 5);
    if rc < 0 {
        release(s);
        return Err(rc);
    }
    linux::flush(code, code + page);
    Ok(s)
}
unsafe fn aux_value(key: usize) -> Result<usize, i32> {
    // A raw auxv read avoids libc's sysconf and its internal state.
    let fd = linux::syscall(
        linux::NR[3],
        [
            (-100isize) as usize,
            c"/proc/self/auxv".as_ptr() as usize,
            0x80000,
            0,
            0,
            0,
        ],
    );
    let fd = linux::proc_fd(fd)?;
    let mut data = [0usize; 128];
    let r = linux::syscall(
        linux::NR[4],
        [fd as usize, data.as_mut_ptr() as usize, 1024, 0, 0, 0],
    );
    linux::syscall(linux::NR[5], [fd as usize, 0, 0, 0, 0, 0]);
    if r < 0 {
        return Err(r as i32);
    }
    layout::aux(data.get(..r as usize / 8).ok_or(-28)?, key).map_err(|e| e as i32)
}
unsafe fn page_size() -> Result<usize, i32> {
    let p = aux_value(6)?;
    if layout::valid_page(p) {
        Ok(p)
    } else {
        Err(-95)
    }
}
#[cfg(target_arch = "aarch64")]
unsafe fn sign(mut address: usize, sp: usize) -> usize {
    core::arch::asm!(".arch_extension pauth","pacia {address}, {sp}",address=inout(reg)address,sp=in(reg)sp,options(nostack,preserves_flags));
    address
}
#[cfg(target_arch = "aarch64")]
unsafe fn authenticate(mut address: usize, sp: usize) -> usize {
    core::arch::asm!(".arch_extension pauth","autia {address}, {sp}",address=inout(reg)address,sp=in(reg)sp,options(nostack,preserves_flags));
    address
}
unsafe fn synthesize(s: &mut Site) -> Result<(), i32> {
    let base = s.code;
    let site = s as *mut Site as u64;
    let arm = cfg!(target_arch = "aarch64");
    let bytes = core::slice::from_raw_parts_mut(base as *mut u8, s.page);
    let slot = |n| layout::slot(s.page, n).map_err(|e| e as i32);
    let (a, b) = slot(0)?;
    let (c, d) = slot(1)?;
    let dest = if s.got_slot == 0 { base + c } else { s.target };
    if s.mode != 0 {
        let entry = if s.mode == 8 {
            ih_fast_entry
        } else {
            ih_int_entry
        };
        if !arm {
            s.original = base + c;
        }
        let stub = engine::thunk::fast(
            if arm { 183 } else { 62 },
            base as u64,
            site,
            entry as *const () as u64,
            dest as u64,
        )
        .map_err(|e| e as i32)?;
        engine::write(bytes, a, &stub).map_err(|e| e as i32)?;
    } else {
        patch::entry(
            bytes.get_mut(a..b).ok_or(-28)?,
            base as u64,
            site,
            ih_entry as *const () as u64,
            if arm { 183 } else { 62 },
            dest as u64,
        )
        .map_err(|e| e as i32)?;
    }
    let body = bytes.get_mut(c..d).ok_or(-28)?;
    if s.got_slot != 0 {
        if !arm {
            patch::indirect(body, s.target as u64).map_err(|e| e as i32)?
        }
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    let p = {
        let src = core::slice::from_raw_parts(s.target as *const u8, 32);
        let pad = if s.hotpatch {
            core::slice::from_raw_parts((s.target - 5) as *const u8, 5)
        } else {
            &[]
        };
        patch::intel(src, pad, s.target, s.live, base, body).map_err(|e| e as i32)?
    };
    #[cfg(target_arch = "aarch64")]
    let p = {
        if s.target & 3 != 0 {
            return Err(-22);
        }
        let p = patch::arm64(*(s.target as *const [u32; 3]), s.target, s.live, base, body)
            .map_err(|e| e as i32)?;
        s.pac = p.pac && aux_value(16)? & (1 << 30) != 0;
        p
    };
    s.patch = Some(p);
    Ok(())
}
#[cfg(target_arch = "x86_64")]
unsafe fn patch(s: &Site, p: &patch::Patch) {
    let d = p.word as i32;
    if s.hotpatch {
        core::ptr::write(p.at as *mut u8, 0xe9);
        core::ptr::write_unaligned((p.at + 1) as *mut i32, d);
        core::sync::atomic::fence(Ordering::SeqCst);
        (*(s.target as *const core::sync::atomic::AtomicU16))
            .store(engine::hotpatch::JUMP, Ordering::SeqCst);
        return;
    }
    if s.live {
        let mut bytes = [0x90u8; 8];
        bytes[0] = 0xe9;
        bytes[1..5].copy_from_slice(&d.to_le_bytes());
        (*(p.at as *const core::sync::atomic::AtomicU64))
            .store(u64::from_le_bytes(bytes), Ordering::SeqCst);
        return;
    }
    core::ptr::write(p.at as *mut u8, 0xe9);
    core::ptr::write_unaligned((p.at + 1) as *mut i32, d);
    for i in 5..p.len {
        core::ptr::write((p.at + i) as *mut u8, 0x90);
    }
}
#[cfg(target_arch = "x86_64")]
#[repr(C)]
struct Registers {
    r15: u64,
    r14: u64,
    r13: u64,
    r12: u64,
    r10: u64,
    r9: u64,
    r8: u64,
    rdi: u64,
    rsi: u64,
    rbp: u64,
    rbx: u64,
    rdx: u64,
    rcx: u64,
    rax: u64,
    flags: u64,
    r11: u64,
}
#[cfg(target_arch = "x86_64")]
#[no_mangle]
unsafe extern "C" fn ih_dispatch(site: *mut Site, r: *mut Registers) -> usize {
    let sp = r as usize + 256;
    let regs = &mut *r;
    let mut c = Context {
        args: [
            regs.rdi, regs.rsi, regs.rdx, regs.rcx, regs.r8, regs.r9, 0, 0,
        ],
        retval: regs.rax,
        sp: sp as u64,
        ip: 0,
        flags: regs.flags,
        override_value: 0,
        overridden: 0,
        gpr: [
            regs.rax, regs.rbx, regs.rcx, regs.rdx, regs.rsi, regs.rdi, regs.rbp, sp as u64,
            regs.r8, regs.r9, regs.r10, regs.r11, regs.r12, regs.r13, regs.r14, regs.r15, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
    };
    let (dest, value) = dispatch(site, &mut c, sp as *mut usize);
    if let Some(v) = value {
        regs.rax = v;
    }
    dest
}
// r is the first saved integer. Return stubs supply only the result registers.
#[no_mangle]
unsafe extern "C" fn ih_dispatch_fast(site: *mut Site, r: *mut usize) -> usize {
    let mut storage = core::mem::MaybeUninit::<Context>::uninit();
    let words = storage.as_mut_ptr().cast::<u64>();
    for i in 0..core::mem::size_of::<Context>() / 8 {
        words.add(i).write_volatile(0);
    }
    let c = storage.assume_init_mut();
    let arm = cfg!(target_arch = "aarch64");
    let n = if arm { 8 } else { 6 };
    let ret = r.wrapping_add(9);
    // Arm places Q0..7 above the saved LR. PAC uses the original entry SP.
    let vectors = 16 * usize::from(arm && !site.is_null() && (*site).mode == 8);
    let sp = ret.wrapping_add(usize::from(arm) + vectors) as usize;
    if !site.is_null() {
        for i in 0..n {
            c.args.as_mut_ptr().add(i).write_volatile(*r.add(i) as u64);
        }
        c.sp = sp as u64;
    }
    let result = r.add(if arm || site.is_null() { 0 } else { 6 });
    c.retval = *result as u64;
    let (dest, value) = dispatch(site, c, ret);
    if let Some(v) = value {
        *result = v as usize;
        #[cfg(target_arch = "aarch64")]
        if (*site).pac {
            *ret = authenticate(*ret, sp);
        }
        return ih_fast_override as *const () as usize;
    }
    dest
}
#[inline(always)]
unsafe fn dispatch(site: *mut Site, c: &mut Context, ret: *mut usize) -> (usize, Option<u64>) {
    let tls = &*ih_tls_address().cast::<Tls>();
    if site.is_null() {
        let depth = tls.depth.load(Ordering::Relaxed);
        // Only stubs installed by a successful push reach this path.
        let f = &*tls.frames.get().cast::<Frame>().add(depth - 1);
        #[allow(unused_mut)]
        let (s, mut destination, sp) = (f.site, f.ret, f.sp);
        let s = &*s;
        c.ip = s.target as u64;
        c.sp = sp as u64;
        #[cfg(target_arch = "aarch64")]
        if s.pac {
            destination = authenticate(destination, sp);
        }
        invoke(s, s.leave, c, tls);
        engine::return_stack::release(&tls.depth);
        s.active.fetch_sub(1, Ordering::Release);
        return (destination, None);
    }
    let s = &*site;
    if s.enabled.load(Ordering::Acquire) != 1 {
        return (s.original, None);
    }
    s.active.fetch_add(1, Ordering::Relaxed);
    c.ip = s.target as u64;
    let entry_sp = c.sp as usize;
    invoke(s, s.entry, c, tls);
    invoke(s, s.replace, c, tls);
    if c.overridden != 0 {
        s.active.fetch_sub(1, Ordering::Release);
        return (ih_override as *const () as usize, Some(c.override_value));
    }
    if s.leave.is_some() && tls.guard.load(Ordering::Relaxed) == 0 {
        if let Some(d) = engine::return_stack::reserve(&tls.depth) {
            let frame = tls.frames.get().cast::<Frame>().add(d);
            core::ptr::write(
                frame,
                Frame {
                    site,
                    ret: *ret,
                    sp: entry_sp,
                },
            );
            #[allow(unused_mut)]
            let mut stub = match s.mode {
                8 => ih_fast_return,
                16 => ih_int_return,
                _ => ih_return,
            } as *const () as usize;
            #[cfg(target_arch = "aarch64")]
            if s.pac {
                stub = sign(stub, entry_sp);
            }
            *ret = stub;
            return (s.original, None);
        }
    }
    s.active.fetch_sub(1, Ordering::Release);
    (s.original, None)
}
unsafe fn invoke(s: &Site, callback: Option<Callback>, c: &mut Context, tls: &Tls) {
    if let Some(cb) = callback {
        if tls.guard.swap(1, Ordering::Relaxed) != 0 {
            return;
        }
        cb(c, s.user);
        tls.guard.store(0, Ordering::Relaxed);
    }
}
#[cfg(target_arch = "aarch64")]
unsafe fn patch(_: &Site, p: &patch::Patch) {
    (*(p.at as *const core::sync::atomic::AtomicU32)).store(p.word, Ordering::SeqCst);
}
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct Registers {
    x: [u64; 31],
    flags: u64,
}
#[cfg(target_arch = "aarch64")]
#[no_mangle]
unsafe extern "C" fn ih_dispatch(site: *mut Site, r: *mut Registers) -> usize {
    let sp = r as usize + 800;
    let regs = &mut *r;
    let mut storage = core::mem::MaybeUninit::<Context>::uninit();
    let words = storage.as_mut_ptr().cast::<u64>();
    // Volatile initialization cannot become a call to an intercepted host memset.
    for i in 0..core::mem::size_of::<Context>() / 8 {
        core::ptr::write_volatile(words.add(i), 0);
    }
    let c = storage.assume_init_mut();
    for i in 0..8 {
        core::ptr::write_volatile(c.args.as_mut_ptr().add(i), regs.x[i]);
    }
    c.retval = regs.x[0];
    c.sp = sp as u64;
    c.flags = regs.flags;
    // Keep snapshots independent of host memcpy, which may itself be hooked.
    for i in 0..31 {
        core::ptr::write_volatile(c.gpr.as_mut_ptr().add(i), regs.x[i]);
    }
    c.gpr[16] = *((sp - 32) as *const u64);
    c.gpr[17] = *((sp - 24) as *const u64);
    c.gpr[31] = sp as u64;
    let (dest, value) = dispatch(site, c, &mut regs.x[30] as *mut u64 as *mut usize);
    if let Some(v) = value {
        regs.x[0] = v;
        if (*site).pac {
            regs.x[30] = authenticate(regs.x[30] as usize, sp) as u64;
        }
    }
    if site.is_null() {
        regs.x[30] = dest as u64;
        ih_override as *const () as usize
    } else {
        dest
    }
}

/// Cold-plane pointer substitution for an embedding-resolved GOT/data slot.
/// Replacement and original functions are owned by the embedding application.
#[no_mangle]
pub unsafe extern "C" fn ih_pointer_replace(
    slot: *mut *mut c_void,
    expected: *mut c_void,
    replacement: *mut c_void,
) -> i32 {
    if slot.is_null() || !(slot as usize).is_multiple_of(core::mem::align_of::<AtomicPtr<c_void>>())
    {
        return -22;
    }
    let permissions = match linux::pointer_perms(slot as usize) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let pointer = &*slot.cast::<AtomicPtr<c_void>>();
    if pointer.load(Ordering::Acquire) != expected {
        return -17;
    }
    let page = match page_size() {
        Ok(p) => p,
        Err(e) => return e,
    };
    let Ok((start, _)) = layout::pages(slot as usize, 8, page) else {
        return -22;
    };
    if permissions == 1 {
        let rc = linux::protect(start, page, 3);
        if rc < 0 {
            return rc;
        }
    }
    let changed = pointer
        .compare_exchange(expected, replacement, Ordering::SeqCst, Ordering::Acquire)
        .is_ok();
    if permissions == 1 {
        let rc = linux::protect(start, page, 1);
        if rc < 0 {
            return rc;
        }
    }
    if changed {
        0
    } else {
        -17
    }
}
