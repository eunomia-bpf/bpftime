#![no_std]
#![allow(clippy::missing_safety_doc)]
//! Raw in-process callbacks. Serialize control operations. Keep target mappings,
//! callbacks and user data alive until quiescent reclamation. Never dereference
//! a site handle. Retain a non-null handle even when attachment returns an error.
//! See the [integration contract].
//!
//! [integration contract]:
//!     https://github.com/eunomia-bpf/verihook/blob/main/docs/bpftime-integration.md
use abi::Transfer;
use core::{
    arch::global_asm,
    cell::UnsafeCell,
    ffi::{c_char, c_void},
    mem::MaybeUninit,
    ptr::{self, null_mut},
    sync::atomic::{AtomicPtr, AtomicUsize, Ordering::*},
};
use engine::{
    abi, layout,
    lifecycle::{self, Event, State},
    patch, registry, return_stack,
};
use inline_hook_core as engine;
use return_stack::{release_step, reserve_step, Frames};

// Keep validation ahead of publication and preserve the original errno.
macro_rules! ensure {
    ($ok:expr, $error:expr) => {
        if !$ok {
            return Err($error);
        }
    };
}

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

pub use engine::{
    abi::Context,
    lifecycle::{IH_FAST_ABI, IH_HOTPATCH, IH_INT_ONLY, IH_LIVE, IH_QUIESCENT},
};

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
    relro: bool,
    stub: usize,
    bias: usize,
    pac: bool,
    plan: lifecycle::Plan,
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
const _: () = {
    use core::mem::{offset_of, size_of};
    assert!(size_of::<Tls>() == return_stack::TLS_SIZE);
    assert!(offset_of!(Tls, frames) + offset_of!(Frames, saving) == return_stack::SAVE_GUARD);
    assert!(offset_of!(Frames, previous) - offset_of!(Frames, returns) == return_stack::PREVIOUS);
    assert!(registry::CAPACITY <= 256);
};

#[repr(C)]
struct Tls {
    guard: AtomicUsize,
    depth: AtomicUsize,
    frames: UnsafeCell<Frames>,
}

#[link(name = "c")]
unsafe extern "C" {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn ih_return_offset() -> usize;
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
    let xcr0 = if abi::osxsave(c.ecx) {
        core::arch::x86_64::_xgetbv(0) as u32
    } else {
        0
    };
    IH_XSAVE_MASK.store(abi::xsave_mask(c.ecx, xcr0), Release);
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
    let plan = lifecycle::plan(target, o.flags, got != 0, ARM).map_err(errno)?;
    let slots = slots();
    let (index, _) = slots.plan(target, got).map_err(errno)?;
    let site = prepare(target, o, got, plan)?;
    let id = slots
        .reserve(site as usize, target, got)
        .inspect_err(|_| release(site))
        .map_err(errno)?;
    // Serialized reserve repeats the same plan. A pending return pins this slot.
    (*site).index = index as u8;
    RETURN_SITES.get_unchecked(index).store(site, Release);
    let s = &*site;
    if got != 0 {
        s.enabled.store(State::Enabled as usize, Release);
    }
    let result = change(s, false);
    if let Some(state) = lifecycle::published(result.is_ok(), matches!(result, Ok(0))) {
        s.enabled.store(state as usize, Release);
        *out = id as Handle;
    } else {
        slots.take(id).map_err(errno)?;
        release(site);
    }
    result
}

unsafe fn toggle(handle: Handle, event: Option<Event>) -> Result<i32> {
    let s = find(handle)?;
    let next = lifecycle::toggle(s.enabled.load(Acquire), event, s.active.load(Acquire))?;
    if next == State::Reclaimed {
        checked(change(s, true)?)?;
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

// Err means no code was changed. Ok retains the result of restoring RX.
#[inline(always)]
unsafe fn change(s: &Site, restore: bool) -> Result<i32> {
    let Some(p) = &s.patch else {
        let (from, to) = engine::got::exchange(s.target, s.code, restore);
        return replace(s.got_slot, from, to, s.relro, restore);
    };
    let (start, len) = layout::pages(p.at, p.len, s.page).map_err(errno)?;
    let bytes = p.saved.get(..p.len).ok_or(-22)?;
    let permissions = abi::text_write(s.plan.live, restore);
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
    Ok(os::protect(start, len, abi::RX))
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
        let rc = os::syscall(abi::ARCH_PRCTL, [abi::SHSTK_STATUS, ptr, 0, 0, 0, 0]);
        return abi::check_leave(rc, status);
    }
    Ok(())
}

unsafe fn page_size() -> Result<usize> {
    let page = os::page_size()?;
    ensure!(layout::valid_page(page), -95);
    Ok(page)
}

unsafe fn prepare(
    target: usize,
    o: &Options,
    got_slot: usize,
    plan: lifecycle::Plan,
) -> Result<*mut Site> {
    #[cfg(target_arch = "x86_64")]
    initialize_vectors();
    check_leave(o.leave)?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let offset = ih_return_offset();
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let offset = abi::RETURN_PC;
    let stub = abi::select(
        plan.mode,
        ih_return as *const () as usize,
        ih_fast_return as *const () as usize,
        ih_int_return as *const () as usize,
    ) + offset;
    let relro = got_slot != 0 && pointer_perms(got_slot)?;
    let page = page_size()?;
    let (candidates, count) = os::candidates(plan.start, plan.window, page)?;
    let code = candidates
        .get(..count)
        .ok_or(-28)?
        .iter()
        .find_map(|&addr| os::map(addr, page, true).ok())
        .ok_or(-12)?;
    let data = os::map(0, page, false).inspect_err(|_| os::unmap(code, page))?;
    let s = data as *mut Site;
    s.write(Site {
        enabled: AtomicUsize::new(0),
        active: AtomicUsize::new(0),
        target,
        patch: None,
        code,
        original: code + plan.continuation,
        page,
        entry: o.entry,
        leave: AtomicPtr::new(callback_ptr(o.leave)),
        index: 0,
        replace: o.replace,
        user: o.user,
        pac: false,
        relro,
        stub,
        bias: return_stack::bias(offset),
        plan,
        got_slot,
    });
    synthesize(&mut *s)
        .and_then(|_| checked(os::protect(code, page, abi::RX)))
        .inspect_err(|_| release(s))?;
    os::flush(code, code + page);
    Ok(s)
}

#[cfg(target_arch = "aarch64")]
macro_rules! pac {
    ($name:ident,$op:literal) => {
        unsafe fn $name(mut address: usize, sp: usize) -> usize {
            core::arch::asm!(".arch_extension pauth",concat!($op," {address}, {sp}"),
                address = inout(reg) address, sp = in(reg) sp, options(nostack,preserves_flags));
            address
        }
    };
}
#[cfg(target_arch = "aarch64")]
pac!(sign, "pacia");
#[cfg(target_arch = "aarch64")]
pac!(authenticate, "autia");

unsafe fn synthesize(s: &mut Site) -> Result<()> {
    let entry = abi::select(
        s.plan.mode,
        ih_entry as *const () as usize,
        ih_fast_entry as *const () as usize,
        ih_int_entry as *const () as usize,
    );
    let page = patch::Page {
        base: s.code,
        site: s as *mut Site as u64,
        target: s.target,
        entry: entry as u64,
        machine: MACHINE,
        got: s.got_slot != 0,
        plan: s.plan,
    };
    let bytes = core::slice::from_raw_parts_mut(s.code as *mut u8, s.page);
    let source = from_raw_parts(s.plan.start as *const u8, s.plan.window);
    s.patch = patch::synthesize(&page, bytes, source).map_err(errno)?;
    #[cfg(target_arch = "aarch64")]
    if s.patch.as_ref().is_some_and(|p| p.pac) {
        s.pac = os::pac()?;
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
unsafe fn patch(s: &Site, p: &patch::Patch) {
    let d = p.word as i32;
    if s.plan.live && !s.plan.hotpatch {
        let word = 0x90909000000000e9 | (u64::from(p.word) << 8);
        (*(p.at as *const core::sync::atomic::AtomicU64)).store(word, SeqCst);
        return;
    }
    ptr::write(p.at as *mut u8, 0xe9);
    ptr::write_unaligned((p.at + 1) as *mut i32, d);
    if s.plan.hotpatch {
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
    let sp = r as usize + abi::FRAME_X86;
    let mut storage = MaybeUninit::uninit();
    let c = context(&mut storage);
    abi::intel_context(c, *r, sp as u64, site.is_null());
    let (dest, value) = dispatch(site, c, sp as *mut usize, &mut (*r)[abi::X86_CARRIER]);
    if let Some(v) = value {
        (*r)[abi::X86_RESULT] = v;
        return ih_override as *const () as usize;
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
unsafe extern "C" fn ih_dispatch_fast(site: *mut Site, r: *mut usize, mut saved: u64) -> Transfer {
    let mut storage = MaybeUninit::uninit();
    let c = context(&mut storage);
    let entry = !site.is_null();
    let vector = ARM && entry && (*site).plan.mode == IH_FAST_ABI;
    let (n, index, offset) = abi::fast_frame(ARM, entry, vector);
    let ret = r.wrapping_add(abi::FAST_LINK);
    let sp = r as usize + offset;
    for i in 0..n {
        c.args.as_mut_ptr().add(i).write_volatile(*r.add(i) as u64);
    }
    c.sp = sp as u64;
    let result = r.add(index);
    c.retval = *result as u64;
    let (mut dest, value) = dispatch(site, c, ret, &mut saved);
    if let Some(v) = value {
        *result = v as usize;
        #[cfg(target_arch = "aarch64")]
        if (*site).pac {
            *ret = authenticate(*ret, sp);
        }
        dest = ih_fast_override as *const () as usize;
    }
    Transfer {
        dest,
        carrier: saved,
    }
}

#[inline(always)]
unsafe fn dispatch(
    site: *mut Site,
    c: &mut Context,
    ret: *mut usize,
    carrier: &mut u64,
) -> (usize, Option<u64>) {
    let tls = &*ih_tls_address().cast::<Tls>();
    // Publish the guard before inspecting or reserving a TLS frame. An
    // interrupt must never inspect a partially initialized reservation.
    struct Reset<'a>(&'a AtomicUsize);
    impl Drop for Reset<'_> {
        fn drop(&mut self) {
            self.0.store(0, Release);
        }
    }
    let guard = tls.guard.swap(1, AcqRel);
    let _reset = (guard == 0).then_some(&tls.guard).map(Reset);
    if !site.is_null() && !return_stack::enter((*site).enabled.load(Acquire), guard) {
        return ((*site).original, None);
    }
    let frames = &mut *tls.frames.get();
    let entry_sp = c.sp as usize;
    let base = frames.returns.as_ptr() as usize;
    let mut depth = tls.depth.load(Acquire);
    while let Some((f, resume)) = frames.top(
        depth,
        entry_sp,
        site.is_null(),
        base.wrapping_add(depth * 8).wrapping_sub(8) == *carrier as usize,
    ) {
        let s = &*RETURN_SITES.get_unchecked(f.site as usize).load(Acquire);
        if resume {
            c.ip = s.target as u64;
            c.sp = f.sp as u64;
            *carrier = f.carrier as u64;
            let leave = core::mem::transmute::<*mut (), Option<Callback>>(s.leave.load(Acquire));
            invoke(s, leave, c);
        }
        let destination = f.pc.wrapping_add(s.bias);
        let _ = tls.depth.try_update(AcqRel, Acquire, release_step);
        s.active.fetch_sub(1, Release);
        if resume {
            return (destination, None);
        }
        depth -= 1;
    }
    let s = &*site;
    s.active.fetch_add(1, AcqRel);
    c.ip = s.target as u64;
    invoke(s, s.entry, c);
    invoke(s, s.replace, c);
    if c.overridden != 0 {
        s.active.fetch_sub(1, Release);
        return (0, Some(c.override_value));
    }
    if !s.leave.load(Acquire).is_null() {
        if let Ok(d) = tls.depth.try_update(AcqRel, Acquire, reserve_step) {
            #[cfg(target_arch = "aarch64")]
            let caller = if s.pac {
                authenticate(*ret, entry_sp)
            } else {
                *ret
            };
            #[cfg(target_arch = "x86_64")]
            let caller = *ret;
            frames.save(d, s.index, entry_sp, caller, *carrier as usize, s.bias);
            *carrier = (base + d * 8) as u64;
            #[allow(unused_mut)]
            let mut stub = s.stub;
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

unsafe fn invoke(s: &Site, callback: Option<Callback>, c: &mut Context) {
    if let Some(cb) = callback {
        cb(c, s.user);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn patch(_: &Site, p: &patch::Patch) {
    (*(p.at as *const core::sync::atomic::AtomicU32)).store(p.word, SeqCst);
}

#[cfg(target_arch = "aarch64")]
#[cfg_attr(target_os = "linux", no_mangle)]
unsafe extern "C" fn ih_dispatch(site: *mut Site, r: *mut abi::Registers) -> usize {
    let sp = r as usize + abi::FRAME_ARM;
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
    let (dest, value) = dispatch(
        site,
        c,
        regs.x.as_mut_ptr().add(abi::ARM_LINK).cast(),
        &mut regs.x[abi::ARM_CARRIER],
    );
    if let Some(v) = value {
        regs.x[0] = v;
        if (*site).pac {
            regs.x[30] = authenticate(regs.x[30] as usize, sp) as u64;
        }
        return ih_override as *const () as usize;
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
    return engine::got::DARWIN_FIND;
}

#[no_mangle]
pub unsafe extern "C" fn ih_got_attach(slot: Slot, opts: *const Options, out: *mut Handle) -> i32 {
    if opts.is_null() || out.is_null() {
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
    let at = slot as usize;
    pointer_perms(at)
        .and_then(|ro| replace(at, expected as usize, replacement as usize, ro, false))
        .unwrap_or_else(|e| e)
}

unsafe fn pointer_perms(addr: usize) -> Result<bool> {
    ensure!(engine::got::valid_slot(addr), -22);
    abi::slot_write(os::perms(addr, 8)?).map_err(errno)
}

unsafe fn replace(at: usize, from: usize, to: usize, ro: bool, retry: bool) -> Result<i32> {
    use engine::got::{exchange_result, slot_action, SlotAction};
    let pointer = &*(at as *const AtomicUsize);
    let page = page_size()?;
    let (start, _) = layout::pages(at, 8, page).map_err(|_| -22)?;
    let protect = |mask| {
        if ro {
            os::protect(start, page, mask)
        } else {
            0
        }
    };
    match slot_action(pointer.load(Acquire), from, to, retry) {
        SlotAction::Reject => Err(-17),
        SlotAction::RestoreOnly => Ok(protect(abi::READ)),
        SlotAction::Exchange => {
            checked(protect(abi::RW))?;
            let written = pointer.compare_exchange(from, to, SeqCst, Acquire).is_ok();
            exchange_result(written, protect(abi::READ))
        }
    }
}
