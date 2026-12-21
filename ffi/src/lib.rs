#![no_std]
#![allow(clippy::missing_safety_doc)]
//! Raw in-process callbacks. Serialize control operations. Keep target mappings,
//! callbacks and user data alive until quiescent reclamation. Never dereference
//! a site handle. Retain a non-null handle even when attachment returns an error.
//! See the [integration contract].
//!
//! [integration contract]:
//!     https://github.com/eunomia-bpf/verihook/blob/main/docs/bpftime-integration.md
use core::{
    arch::global_asm,
    cell::UnsafeCell,
    ffi::{c_char, c_void},
    mem::MaybeUninit,
    ptr::{self, null_mut},
    sync::atomic::{AtomicPtr, AtomicUsize, Ordering::*},
};
use engine::{
    layout,
    lifecycle::{transition, Event, State},
    patch, registry, thunk,
};
use inline_hook_core as engine;

// Keep validation ahead of publication and preserve the original errno.
macro_rules! ensure {
    ($ok:expr, $error:expr) => {
        if !$ok {
            return Err($error);
        }
    };
}

#[cfg(any(target_os = "linux", target_arch = "x86_64"))]
use core::slice::from_raw_parts;

#[cfg(target_os = "linux")]
mod got;

#[cfg_attr(target_os = "macos", path = "darwin.rs")]
#[cfg_attr(target_os = "linux", path = "linux.rs")]
mod os;

const ARM: bool = cfg!(target_arch = "aarch64");
const MACHINE: u16 = if ARM { 183 } else { 62 };

global_asm!(
    include_str!(concat!(env!("OUT_DIR"), "/dispatch.s")),
    #[cfg(target_os = "macos")]
    dispatch = sym ih_dispatch,
    #[cfg(target_os = "macos")]
    fast_dispatch = sym ih_dispatch_fast,
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    mask = sym IH_XSAVE_MASK,
);

#[cfg(ih_standalone)]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe extern "C" {
        fn ih_unreachable_panic() -> !;
    }
    unsafe { ih_unreachable_panic() }
}

pub const IH_QUIESCENT: u64 = 1;
pub const IH_LIVE: u64 = 2;
pub const IH_HOTPATCH: u64 = 4;
pub const IH_FAST_ABI: u64 = 8;
pub const IH_INT_ONLY: u64 = 16;
const LIVE_HOTPATCH: u64 = IH_LIVE | IH_HOTPATCH;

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

pub type Callback = unsafe extern "C" fn(*mut Context, Pointer);
type Pointer = *mut c_void;

#[repr(C)]
pub struct Options {
    pub entry: Option<Callback>,
    pub leave: Option<Callback>,
    pub replace: Option<Callback>,
    pub user: Pointer,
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
    leave: AtomicPtr<()>,
    index: u8,
    replace: Option<Callback>,
    user: Pointer,
    patch: Option<patch::Patch>,
}

type Slot = *mut Pointer;
// Handles encode registry generations. Only the registry can resolve a Site.
type Handle = *mut Site;
type Result<T> = core::result::Result<T, i32>;

#[cfg(target_arch = "x86_64")]
const _: () = assert!(core::mem::offset_of!(Site, original) == 40);
const _: () = assert!(core::mem::size_of::<Tls>() == 592);
const _: () = assert!(registry::CAPACITY <= 256);

#[repr(C, packed)]
struct Frame {
    index: u8,
    ret: usize,
}

#[repr(C)]
struct Tls {
    guard: AtomicUsize,
    depth: AtomicUsize,
    frames: UnsafeCell<[Frame; 64]>,
}

#[link(name = "c")]
unsafe extern "C" {
    fn ih_tls_address() -> Pointer;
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
#[cfg_attr(target_os = "linux", no_mangle)]
static IH_XSAVE_MASK: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

#[cfg(target_arch = "x86_64")]
unsafe fn initialize_vectors() {
    let c = core::arch::x86_64::__cpuid(1);
    let mask = if c.ecx & (1 << 27) != 0 {
        core::arch::x86_64::_xgetbv(0) as u32 & 0xe7
    } else {
        0
    };
    IH_XSAVE_MASK.store(mask, Relaxed);
}

// Only serialized control calls access the registry. Dispatch sees immutable site data
// and atomics, never the registry or the external generation token.
static RETURN_SITES: [AtomicPtr<Site>; registry::CAPACITY] =
    [const { AtomicPtr::new(null_mut()) }; registry::CAPACITY];
static mut SITES: registry::Registry = registry::INITIAL;

unsafe fn slots() -> &'static mut registry::Registry {
    let registry = &raw mut SITES;
    &mut *registry
}

unsafe fn find(handle: Handle) -> Result<&'static Site> {
    let (_, e) = slots().find(handle as usize).map_err(errno)?;
    Ok(&*(e.site as *const Site))
}

#[no_mangle]
pub unsafe extern "C" fn ih_attach(target: Pointer, opts: *const Options, out: *mut Handle) -> i32 {
    attach(target as usize, 0, opts, out).unwrap_or_else(|e| e)
}

unsafe fn attach(target: usize, got: usize, opts: *const Options, out: *mut Handle) -> Result<i32> {
    ensure!(target != 0 && !opts.is_null() && !out.is_null(), -22);
    *out = null_mut();
    let o = &*opts;
    let mode = thunk::mode(o.flags).map_err(errno)?;
    let policy = o.flags & (IH_QUIESCENT | IH_LIVE | IH_HOTPATCH);
    let inline = policy == IH_QUIESCENT || !ARM && policy == LIVE_HOTPATCH;
    ensure!(policy == IH_LIVE || got == 0 && inline, -95);
    let slots = slots();
    let (index, _) = slots.plan(target, got).map_err(errno)?;
    let site = prepare(target, o, got, mode)?;
    let id = slots
        .reserve(site as usize, target, got)
        .inspect_err(|_| release(site))
        .map_err(errno)?;
    // Serialized reserve repeats the same plan. A pending return pins this slot.
    (*site).index = index as u8;
    RETURN_SITES.get_unchecked(index).store(site, Release);
    let s = &*site;
    let enabled = transition(State::Prepared, Event::Publish).map_err(errno)?;
    let result = if got != 0 {
        s.enabled.store(enabled as usize, Release);
        let rc = swap(s, false);
        (rc >= 0 || (*(got as *const AtomicUsize)).load(Acquire) == s.code)
            .then_some(rc)
            .ok_or(rc)
    } else {
        change(s, false).inspect(|&rc| {
            let state = if rc < 0 { State::Disabled } else { enabled };
            s.enabled.store(state as usize, Release);
        })
    };
    if result.is_ok() {
        *out = id as Handle;
    } else {
        slots.take(id).map_err(errno)?;
        release(site);
    }
    result
}

unsafe fn toggle(handle: Handle, event: Option<Event>) -> Result<i32> {
    let s = find(handle)?;
    let event = event.unwrap_or_else(|| Event::Reclaim {
        quiescent: true,
        active: s.active.load(Acquire),
    });
    let reclaim = matches!(event, Event::Reclaim { .. });
    let state = engine::lifecycle::decode(s.enabled.load(Acquire));
    let next = state
        .and_then(|current| transition(current, event))
        .map_err(|e| if reclaim { -16 } else { errno(e) })?;
    if reclaim {
        let rc = if s.got_slot != 0 {
            swap(s, true)
        } else {
            change(s, true)?
        };
        checked(rc)?;
        let site = slots().take(handle as usize).map_err(errno)?;
        s.enabled.store(next as usize, Release);
        release(site as *mut Site);
    } else {
        s.enabled.store(next as usize, Release);
    }
    Ok(0)
}

#[no_mangle]
pub unsafe extern "C" fn ih_detach(handle: Handle) -> i32 {
    toggle(handle, Some(Event::Disable)).unwrap_or_else(|e| e)
}

#[no_mangle]
pub unsafe extern "C" fn ih_enable(handle: Handle) -> i32 {
    toggle(handle, Some(Event::Enable)).unwrap_or_else(|e| e)
}

unsafe fn swap(s: &Site, restore: bool) -> i32 {
    let (from, to) = engine::got::exchange(s.target, s.code, restore);
    ih_pointer_replace(s.got_slot as *mut _, from as *mut _, to as *mut _)
}

// Err means no code was changed. Ok retains the result of restoring RX.
#[inline(always)]
unsafe fn change(s: &Site, restore: bool) -> Result<i32> {
    let p = s.patch.as_ref().ok_or(-22)?;
    let (start, len) = layout::pages(p.at, p.len, s.page).map_err(errno)?;
    let bytes = p.saved.get(..p.len).ok_or(-22)?;
    let permissions = if !restore && s.live { 7 } else { 3 };
    checked(os::protect(start, len, permissions))?;
    if restore {
        // Volatile stores avoid calling a host memcpy on the page being patched.
        for (i, v) in bytes.iter().enumerate() {
            ptr::write_volatile((p.at + i) as *mut u8, *v)
        }
    } else {
        patch(s, p)
    }
    os::flush(p.at, p.at + p.len);
    Ok(os::protect(start, len, 5))
}

#[no_mangle]
pub unsafe extern "C" fn ih_reclaim_quiescent(handle: Handle) -> i32 {
    toggle(handle, None).unwrap_or_else(|e| e)
}

unsafe fn release(s: *mut Site) {
    let (code, page) = ((*s).code, (*s).page);
    os::unmap(code, page);
    os::unmap(s as usize, page);
}

fn errno(e: engine::Error) -> i32 {
    e as i32
}

fn checked(rc: i32) -> Result<()> {
    (rc >= 0).then_some(()).ok_or(rc)
}

fn callback_ptr(cb: Option<Callback>) -> *mut () {
    cb.map_or(null_mut(), |f| f as *mut ())
}

#[no_mangle]
pub unsafe extern "C" fn ih_set_leave(handle: Handle, leave: Option<Callback>) -> i32 {
    find(handle)
        .and_then(|s| {
            check_leave(leave)?;
            s.leave.store(callback_ptr(leave), Release);
            Ok(0)
        })
        .unwrap_or_else(|e| e)
}

unsafe fn check_leave(_leave: Option<Callback>) -> Result<()> {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    if _leave.is_some() {
        let mut status = 0usize;
        let ptr = &raw mut status as usize;
        let rc = os::syscall(158, [0x5005, ptr, 0, 0, 0, 0]);
        ensure!(rc != 0 || status & 1 == 0, -95);
        ensure!(rc >= 0 || matches!(rc, -22 | -38), rc as i32);
    }
    Ok(())
}

unsafe fn page_size() -> Result<usize> {
    let page = os::page_size()?;
    ensure!(layout::valid_page(page), -95);
    Ok(page)
}

unsafe fn prepare(target: usize, o: &Options, got_slot: usize, mode: u64) -> Result<*mut Site> {
    #[cfg(target_arch = "x86_64")]
    initialize_vectors();
    check_leave(o.leave)?;
    let hotpatch = o.flags & IH_HOTPATCH != 0;
    let pad = if hotpatch { 5 } else { 0 };
    let start = target.checked_sub(pad).ok_or(-95)?;
    let page = page_size()?;
    let window = if got_slot == 0 { 32 + pad } else { 1 };
    let (candidates, count) = os::candidates(start, window, page)?;
    let code = candidates
        .get(..count)
        .ok_or(-28)?
        .iter()
        .find_map(|&addr| os::map(addr, page, true).ok())
        .ok_or(-12)?;
    let data = os::map(0, page, false).inspect_err(|_| os::unmap(code, page))?;
    let s = data as *mut Site;
    let offset = if ARM { 64 } else { 116 };
    s.write(Site {
        enabled: AtomicUsize::new(0),
        active: AtomicUsize::new(0),
        target,
        patch: None,
        code,
        original: code + offset,
        page,
        entry: o.entry,
        leave: AtomicPtr::new(callback_ptr(o.leave)),
        index: 0,
        replace: o.replace,
        user: o.user,
        pac: false,
        live: o.flags & IH_LIVE != 0,
        hotpatch,
        got_slot,
        mode,
    });
    synthesize(&mut *s)
        .and_then(|_| checked(os::protect(code, page, 5)))
        .inspect_err(|_| release(s))?;
    os::flush(code, code + page);
    Ok(s)
}

#[cfg(target_arch = "aarch64")]
unsafe fn sign(mut address: usize, sp: usize) -> usize {
    core::arch::asm!(
        ".arch_extension pauth",
        "pacia {address}, {sp}",
        address = inout(reg) address,
        sp = in(reg) sp,
        options(nostack, preserves_flags),
    );
    address
}

#[cfg(target_arch = "aarch64")]
unsafe fn authenticate(mut address: usize, sp: usize) -> usize {
    core::arch::asm!(
        ".arch_extension pauth",
        "autia {address}, {sp}",
        address = inout(reg) address,
        sp = in(reg) sp,
        options(nostack, preserves_flags),
    );
    address
}

unsafe fn synthesize(s: &mut Site) -> Result<()> {
    let base = s.code;
    let pc = base as u64;
    let site = s as *mut Site as u64;
    let bytes = core::slice::from_raw_parts_mut(base as *mut u8, s.page);
    let slot = |n| layout::slot(s.page, n).map_err(errno);
    let (a, b) = slot(0)?;
    let (c, d) = slot(1)?;
    let dest = if s.got_slot == 0 { base + c } else { s.target } as u64;
    let entry = match s.mode {
        IH_FAST_ABI => ih_fast_entry,
        IH_INT_ONLY => ih_int_entry,
        _ => ih_entry,
    } as *const () as u64;
    if s.mode == 0 {
        let front = bytes.get_mut(a..b).ok_or(-28)?;
        patch::entry(front, pc, site, entry, MACHINE, dest).map_err(errno)?;
    } else {
        if !ARM {
            s.original = base + c;
        }
        let stub = thunk::fast(MACHINE, pc, site, entry, dest).map_err(errno)?;
        engine::write(bytes, a, &stub).map_err(errno)?;
    }
    let body = bytes.get_mut(c..d).ok_or(-28)?;
    if s.got_slot != 0 {
        if !ARM {
            patch::indirect(body, dest).map_err(errno)?;
        }
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    let p = {
        let src = from_raw_parts(s.target as *const u8, 32);
        let pad = if s.hotpatch {
            from_raw_parts((s.target - 5) as *const u8, 5)
        } else {
            &[]
        };
        patch::intel(src, pad, s.target, s.live, base, body).map_err(errno)?
    };
    #[cfg(target_arch = "aarch64")]
    let p = {
        ensure!(s.target & 3 == 0, -22);
        let p = patch::arm64(*(s.target as *const [u32; 3]), s.target, s.live, base, body)
            .map_err(errno)?;
        s.pac = p.pac && os::pac()?;
        p
    };
    s.patch = Some(p);
    Ok(())
}

#[cfg(target_arch = "x86_64")]
unsafe fn patch(s: &Site, p: &patch::Patch) {
    let d = p.word as i32;
    if s.live && !s.hotpatch {
        let word = 0x90909000000000e9 | (u64::from(p.word) << 8);
        (*(p.at as *const core::sync::atomic::AtomicU64)).store(word, SeqCst);
        return;
    }
    ptr::write(p.at as *mut u8, 0xe9);
    ptr::write_unaligned((p.at + 1) as *mut i32, d);
    if s.hotpatch {
        core::sync::atomic::fence(SeqCst);
        (*(s.target as *const core::sync::atomic::AtomicU16)).store(engine::hotpatch::JUMP, SeqCst);
        return;
    }
    for i in 5..p.len {
        ptr::write((p.at + i) as *mut u8, 0x90);
    }
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(target_os = "linux", no_mangle)]
unsafe extern "C" fn ih_dispatch(site: *mut Site, r: *mut [u64; 16]) -> usize {
    let sp = r as usize + 256;
    let [r15, r14, r13, r12, r10, r9, r8, di, si, bp, bx, dx, cx, ax, flags, r11] = *r;
    let mut storage = MaybeUninit::uninit();
    let c = context(&mut storage);
    c.args = [di, si, dx, cx, r8, r9, 0, 0];
    c.retval = ax;
    c.sp = (sp - 8 * usize::from(site.is_null())) as u64;
    c.flags = flags;
    c.gpr[..16].copy_from_slice(&[
        ax, bx, cx, dx, si, di, bp, sp as u64, r8, r9, r10, r11, r12, r13, r14, r15,
    ]);
    let (dest, value) = dispatch(site, c, sp as *mut usize);
    if let Some(v) = value {
        (*r)[13] = v;
    }
    dest
}

// Volatile writes keep the integer path independent of SIMD and host memset.
#[inline(always)]
unsafe fn context(storage: &mut MaybeUninit<Context>) -> &mut Context {
    let words = storage.as_mut_ptr().cast::<u64>();
    for i in 0..core::mem::size_of::<Context>() / 8 {
        words.add(i).write_volatile(0);
    }
    storage.assume_init_mut()
}

#[cfg_attr(target_os = "linux", no_mangle)]
unsafe extern "C" fn ih_dispatch_fast(site: *mut Site, r: *mut usize) -> usize {
    let mut storage = MaybeUninit::uninit();
    let c = context(&mut storage);
    let n = if ARM { 8 } else { 6 };
    let ret = r.wrapping_add(9);
    // Arm places Q0..7 above the saved LR. PAC uses the original entry SP.
    let vectors = 16 * usize::from(ARM && !site.is_null() && (*site).mode == IH_FAST_ABI);
    let sp = ret.wrapping_add(usize::from(ARM) + vectors) as usize;
    if !site.is_null() {
        for i in 0..n {
            c.args.as_mut_ptr().add(i).write_volatile(*r.add(i) as u64);
        }
        c.sp = sp as u64;
    } else {
        // RET consumed one word on x86. Arm additionally spills Q0..3 in fast mode.
        c.sp = r as u64 + if ARM { 64 } else { 8 };
    }
    let result = r.add(if ARM || site.is_null() { 0 } else { 6 });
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
        let depth = tls.depth.load(Relaxed);
        // Only stubs installed by a successful push reach this path.
        let f = &*tls.frames.get().cast::<Frame>().add(depth - 1);
        let s = &*RETURN_SITES.get_unchecked(f.index as usize).load(Acquire);
        c.ip = s.target as u64;
        #[allow(unused_mut)]
        let mut destination = f.ret;
        #[cfg(target_arch = "aarch64")]
        {
            if s.mode == IH_FAST_ABI {
                c.sp += 64;
            }
            if s.pac {
                destination = authenticate(destination, c.sp as usize);
            }
        }
        let leave = core::mem::transmute::<*mut (), Option<Callback>>(s.leave.load(Acquire));
        invoke(s, leave, c, tls);
        engine::return_stack::release(&tls.depth);
        s.active.fetch_sub(1, Release);
        return (destination, None);
    }
    let s = &*site;
    if s.enabled.load(Acquire) != 1 {
        return (s.original, None);
    }
    s.active.fetch_add(1, Relaxed);
    c.ip = s.target as u64;
    #[cfg(target_arch = "aarch64")]
    let entry_sp = c.sp as usize;
    invoke(s, s.entry, c, tls);
    invoke(s, s.replace, c, tls);
    if c.overridden != 0 {
        s.active.fetch_sub(1, Release);
        return (ih_override as *const () as usize, Some(c.override_value));
    }
    if !s.leave.load(Acquire).is_null() && tls.guard.load(Relaxed) == 0 {
        if let Some(d) = engine::return_stack::reserve(&tls.depth) {
            let frame = tls.frames.get().cast::<Frame>().add(d);
            frame.write(Frame {
                index: s.index,
                ret: *ret,
            });
            #[allow(unused_mut)]
            let mut stub = match s.mode {
                IH_FAST_ABI => ih_fast_return,
                IH_INT_ONLY => ih_int_return,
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
    s.active.fetch_sub(1, Release);
    (s.original, None)
}

unsafe fn invoke(s: &Site, callback: Option<Callback>, c: &mut Context, tls: &Tls) {
    if let Some(cb) = callback.filter(|_| tls.guard.swap(1, Relaxed) == 0) {
        cb(c, s.user);
        tls.guard.store(0, Relaxed);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn patch(_: &Site, p: &patch::Patch) {
    (*(p.at as *const core::sync::atomic::AtomicU32)).store(p.word, SeqCst);
}

#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct Registers {
    x: [u64; 31],
    flags: u64,
}

#[cfg(target_arch = "aarch64")]
#[cfg_attr(target_os = "linux", no_mangle)]
unsafe extern "C" fn ih_dispatch(site: *mut Site, r: *mut Registers) -> usize {
    let sp = r as usize + 800;
    let regs = &mut *r;
    let mut storage = MaybeUninit::uninit();
    let c = context(&mut storage);
    for i in 0..8 {
        ptr::write_volatile(c.args.as_mut_ptr().add(i), regs.x[i]);
    }
    c.retval = regs.x[0];
    c.sp = sp as u64;
    c.flags = regs.flags;
    // Keep snapshots independent of host memcpy, which may itself be hooked.
    for i in 0..31 {
        ptr::write_volatile(c.gpr.as_mut_ptr().add(i), regs.x[i]);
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

/// Exact dlpi_name filter; empty string selects the main executable.
#[no_mangle]
pub unsafe extern "C" fn ih_got_find(
    module: *const c_char,
    symbol: *const c_char,
    out: *mut Slot,
) -> i32 {
    if module.is_null() || symbol.is_null() || out.is_null() {
        return -22;
    }
    *out = null_mut();
    #[cfg(target_os = "linux")]
    return got::find(module, symbol, out);
    #[cfg(target_os = "macos")]
    return -95;
}

#[no_mangle]
pub unsafe extern "C" fn ih_got_attach(slot: Slot, opts: *const Options, out: *mut Handle) -> i32 {
    if slot.is_null() || opts.is_null() || out.is_null() || slot as usize & 7 != 0 {
        return -22;
    }
    *out = null_mut();
    if let Err(e) = pointer_perms(slot as usize) {
        return e;
    }
    let target = (*slot.cast::<AtomicPtr<c_void>>()).load(Acquire);
    attach(target as usize, slot as usize, opts, out).unwrap_or_else(|e| e)
}

/// Cold-plane pointer substitution for an embedding-resolved GOT/data slot.
/// Replacement and original functions are owned by the embedding application.
#[no_mangle]
pub unsafe extern "C" fn ih_pointer_replace(
    slot: Slot,
    expected: Pointer,
    replacement: Pointer,
) -> i32 {
    replace(slot, expected, replacement).unwrap_or_else(|e| e)
}

unsafe fn pointer_perms(addr: usize) -> Result<usize> {
    let permissions = os::perms(addr, 8)?;
    ensure!(matches!(permissions, 1 | 3), -95);
    Ok(permissions)
}

unsafe fn replace(slot: Slot, expected: Pointer, replacement: Pointer) -> Result<i32> {
    let at = slot as usize;
    ensure!(!slot.is_null() && at & 7 == 0, -22);
    let permissions = pointer_perms(at)?;
    let pointer = &*slot.cast::<AtomicPtr<c_void>>();
    ensure!(pointer.load(Acquire) == expected, -17);
    let page = page_size()?;
    let (start, _) = layout::pages(at, 8, page).map_err(|_| -22)?;
    if permissions == 1 {
        checked(os::protect(start, page, 3))?;
    }
    let result = pointer.compare_exchange(expected, replacement, SeqCst, Acquire);
    if permissions == 1 {
        checked(os::protect(start, page, 1))?;
    }
    result.map(|_| 0).map_err(|_| -17)
}
