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
use core::sync::atomic::{AtomicPtr, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use core::{arch::global_asm, cell::UnsafeCell, ffi::*, mem::MaybeUninit, ptr, slice};
use engine::{abi, layout, lifecycle, patch, registry, return_stack};
use inline_hook_core as engine;
use lifecycle::{Event, Plan, State};
use return_stack::{release_step, reserve_step, Frames, Peek, ENTRY_GUARD};
use slice::from_raw_parts;

// Keep validation ahead of publication and preserve the original errno.
macro_rules! ensure {
    ($ok:expr, $error:expr) => {
        if !$ok {
            return Err($error);
        }
    };
}

macro_rules! dispatcher {
    ($mode:expr, $($f:ident),*) => {
        abi::select($mode, $($f as *const () as usize),*)
    };
}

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

pub use engine::abi::Context;
pub use engine::lifecycle::{IH_FAST_ABI, IH_HOTPATCH, IH_INT_ONLY, IH_LIVE, IH_QUIESCENT};
pub use engine::x86;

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
    plan: Plan,
    entry: Option<Callback>,
    leave: AtomicPtr<()>,
    index: u16,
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
    assert!(registry::CAPACITY <= 65535);
};

#[repr(C)]
struct Tls {
    // 0 idle, 1 dispatch bookkeeping, ENTRY_GUARD in entry/replace, caller PC in leave.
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
static IH_XSAVE_MASK: AtomicU32 = AtomicU32::new(0);

// Only serialized control calls access the registry. Dispatch sees immutable site data
// and atomics, never the registry or the external generation token.
static RETURN_SITES: [AtomicPtr<Site>; registry::CAPACITY] =
    [const { AtomicPtr::new(ptr::null_mut()) }; registry::CAPACITY];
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
    *out = ptr::null_mut();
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
    (*site).index = index as u16;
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
    let (buf, mut n, mut word, mut old) = (patch::replacement(p, restore, ARM), p.len, 0, 0);
    if !restore && s.plan.hotpatch {
        n = 5;
    }
    let bytes = buf.get(..n).ok_or(-22)?;
    let atomic = !ARM && p.len <= 8 && (p.at & 7) + p.len <= 8 && (!s.plan.hotpatch || restore);
    let at = (p.at & !7) as *const AtomicU64;
    if atomic {
        word = patch::qword(p, (*at).load(SeqCst), restore).map_err(errno)?;
    }
    let masked = !ARM && !restore && s.plan.quiescent_live;
    if masked {
        os::mask_signals(&mut old)?;
    }
    let result = (|| {
        let quiet = !masked || lifecycle::live_quiescent(s.plan.live, os::single_threaded(), true);
        ensure!(quiet, -95);
        let prot = abi::text_write(s.plan.live, restore);
        checked(os::protect(start, len, prot))?;
        if atomic {
            (*at).store(word, SeqCst);
        } else if ARM && !restore {
            (*(p.at as *const AtomicU32)).store(p.word, SeqCst);
        } else {
            for (i, v) in bytes.iter().enumerate() {
                ptr::write_volatile((p.at + i) as *mut u8, *v);
            }
            if !restore && s.plan.hotpatch {
                core::sync::atomic::fence(SeqCst);
                (*(s.target as *const AtomicU16)).store(engine::hotpatch::JUMP, SeqCst);
            }
        }
        os::flush(p.at, p.at + p.len);
        Ok(os::protect(start, len, abi::RX))
    })();
    if masked {
        os::restore_signals(old);
    }
    result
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
    cb.map_or(ptr::null_mut(), |f| f as *mut ())
}

/// Saved caller return PC of the current leave callback, or zero outside one.
pub fn saved_return_pc() -> usize {
    match unsafe { (*ih_tls_address().cast::<Tls>()).guard.load(Acquire) } {
        1 | ENTRY_GUARD => 0,
        pc => pc,
    }
}

#[no_mangle]
pub extern "C" fn ih_saved_return_pc() -> usize {
    saved_return_pc()
}

unsafe fn stub_matches(s: &Site, pc: usize, _sp: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    if s.pac && pc == sign(s.stub, _sp) {
        return true;
    }
    pc == s.stub
}

/// Resolve a return-stub PC against the current thread's pending return frames.
/// Outside callbacks, or when `pc` does not match a pending frame at or above
/// `min_sp`, returns `pc` unchanged without updating `cursor`.
pub fn resolve_return_pc(mut pc: usize, min_sp: usize, cursor: &mut usize) -> usize {
    let tls = unsafe { &*ih_tls_address().cast::<Tls>() };
    let limit = return_stack::pending_depth(tls.guard.load(Acquire), tls.depth.load(Acquire));
    let (mut cur, mut matched) = ((*cursor).min(limit), None);
    while pc != 0 && cur > 0 {
        cur -= 1;
        let f = match unsafe { &*tls.frames.get() }.peek(cur, limit, min_sp, matched) {
            Peek::Skip => continue,
            Peek::Stop => break,
            Peek::Frame(f) => f,
        };
        let slot = RETURN_SITES.get(f.site as usize);
        let site = slot.and_then(|p| unsafe { p.load(Acquire).as_ref() });
        if let Some(s) = site.filter(|s| unsafe { stub_matches(s, pc, f.sp) }) {
            (pc, *cursor, matched) = (f.pc.wrapping_add(s.bias), cur, Some(f.sp));
        } else if matched.is_some() {
            break;
        }
    }
    pc
}

#[no_mangle]
pub unsafe extern "C" fn ih_resolve_return_pc(pc: usize, min_sp: usize, c: *mut usize) -> usize {
    if !c.is_aligned() {
        return pc;
    }
    c.as_mut().map_or(pc, |c| resolve_return_pc(pc, min_sp, c))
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

unsafe fn prepare(target: usize, o: &Options, got_slot: usize, plan: Plan) -> Result<*mut Site> {
    #[cfg(target_arch = "x86_64")]
    {
        let c = core::arch::x86_64::__cpuid(1);
        let xcr0 = if abi::osxsave(c.ecx) {
            core::arch::x86_64::_xgetbv(0) as u32
        } else {
            0
        };
        IH_XSAVE_MASK.store(abi::xsave_mask(c.ecx, xcr0), Release);
    }
    check_leave(o.leave)?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let offset = ih_return_offset();
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let offset = abi::RETURN_PC;
    let stub = dispatcher!(plan.mode, ih_return, ih_fast_return, ih_int_return) + offset;
    let relro = got_slot != 0 && pointer_perms(got_slot)?;
    let page = page_size()?;
    let (candidates, count) = os::candidates(plan.start, plan.window, page)?;
    let code = candidates
        .into_iter()
        .take(count)
        .find_map(|a| os::map(a, page, true).ok());
    let code = code.ok_or(-12)?;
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
    let mut result = synthesize(&mut *s);
    if !ARM && result == Err(-95) && plan.live && !plan.hotpatch && os::single_threaded() {
        (*s).plan.quiescent_live = true;
        result = synthesize(&mut *s);
    }
    result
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
    let entry = dispatcher!(s.plan.mode, ih_entry, ih_fast_entry, ih_int_entry);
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
#[cfg_attr(target_os = "linux", no_mangle)]
unsafe extern "C" fn ih_dispatch(site: *mut Site, r: *mut [u64; 16]) -> usize {
    let sp = r as usize + abi::FRAME_X86;
    let mut storage = MaybeUninit::uninit();
    let c = context(&mut storage);
    abi::intel_context(c, *r, sp as u64, site.is_null());
    route(site, c, sp as *mut usize, &mut (*r)[abi::X86_CARRIER]).unwrap_or_else(|| {
        (*r)[abi::X86_RESULT] = c.override_value;
        ih_override as *const () as usize
    })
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
unsafe extern "C" fn ih_dispatch_fast(s: *mut Site, r: *mut u64, mut v: u64, fp: u64) -> Transfer {
    let mut storage = MaybeUninit::uninit();
    let c = context(&mut storage);
    let entry = !s.is_null();
    let vector = ARM && entry && (*s).plan.mode == IH_FAST_ABI;
    let (n, index, offset) = abi::fast_frame(ARM, entry, vector);
    let ret = r.wrapping_add(abi::FAST_LINK).cast();
    let sp = r as usize + offset;
    for i in 0..n {
        c.args.as_mut_ptr().add(i).write_volatile(*r.add(i));
    }
    c.sp = sp as u64;
    let (fp_reg, sp_reg) = abi::fast_gpr(ARM);
    ptr::write_volatile(&mut c.gpr[fp_reg], fp);
    ptr::write_volatile(&mut c.gpr[sp_reg], sp as u64);
    let result = r.add(index);
    c.retval = *result;
    let dest = route(s, c, ret, &mut v).unwrap_or_else(|| {
        *result = c.override_value;
        #[cfg(target_arch = "aarch64")]
        if (*s).pac {
            *ret = authenticate(*ret, sp);
        }
        ih_fast_override as *const () as usize
    });
    Transfer { dest, carrier: v }
}

#[inline(always)]
unsafe fn route(s: *mut Site, c: &mut Context, r: *mut usize, p: &mut u64) -> Option<usize> {
    let tls = &*ih_tls_address().cast::<Tls>();
    // Publish the guard before inspecting or reserving a TLS frame. An
    // interrupt must never inspect a partially initialized reservation.
    struct Reset<'a>(&'a AtomicUsize, usize);
    impl Drop for Reset<'_> {
        fn drop(&mut self) {
            self.0.store(self.1, Release);
        }
    }
    let guard = tls.guard.swap(1, AcqRel);
    let _reset = Reset(&tls.guard, guard);
    if !s.is_null() && !return_stack::enter((*s).enabled.load(Acquire), guard) {
        return Some((*s).original);
    }
    let entry_sp = c.sp as usize;
    let base = (*tls.frames.get()).returns.as_ptr() as usize;
    let mut depth = tls.depth.load(Acquire);
    while let Some((f, resume)) = (*tls.frames.get()).top(
        depth,
        entry_sp,
        s.is_null(),
        base.wrapping_add(depth * 8).wrapping_sub(8) == *p as usize,
    ) {
        let s = &*RETURN_SITES.get_unchecked(f.site as usize).load(Acquire);
        let destination = f.pc.wrapping_add(s.bias);
        if resume {
            c.ip = s.target as u64;
            c.sp = f.sp as u64;
            *p = f.carrier as u64;
            if let Some(cb) =
                core::mem::transmute::<*mut (), Option<Callback>>(s.leave.load(Acquire))
            {
                tls.guard.store(destination.max(1), Release);
                cb(c, s.user);
                tls.guard.store(1, Release);
            }
        }
        let _ = tls.depth.try_update(AcqRel, Acquire, release_step);
        s.active.fetch_sub(1, Release);
        if resume {
            return Some(destination);
        }
        depth -= 1;
    }
    let s = &*s;
    s.active.fetch_add(1, AcqRel);
    c.ip = s.target as u64;
    for cb in [s.entry, s.replace].into_iter().flatten() {
        tls.guard.store(ENTRY_GUARD, Release);
        cb(c, s.user);
        tls.guard.store(1, Release);
    }
    let original = (c.overridden == 0).then_some(s.original);
    if original.is_some() && !s.leave.load(Acquire).is_null() {
        if let Some(next) = reserve_step(depth) {
            let (caller, stub) = (*r, s.stub);
            #[cfg(target_arch = "aarch64")]
            let (caller, stub) = if s.pac {
                (authenticate(caller, entry_sp), sign(stub, entry_sp))
            } else {
                (caller, stub)
            };
            // A signal handler may resolve any frame below the published depth.
            (*tls.frames.get()).save(depth, s.index, entry_sp, caller, *p as usize, s.bias);
            tls.depth.store(next, Release);
            *p = (base + depth * 8) as u64;
            *r = stub;
            return original;
        }
    }
    s.active.fetch_sub(1, Release);
    original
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
    let link = regs.x.as_mut_ptr().add(abi::ARM_LINK).cast();
    let dest = route(site, c, link, &mut regs.x[abi::ARM_CARRIER]);
    let Some(dest) = dest else {
        regs.x[0] = c.override_value;
        if (*site).pac {
            regs.x[30] = authenticate(regs.x[30] as usize, sp) as u64;
        }
        return ih_override as *const () as usize;
    };
    if site.is_null() {
        regs.x[30] = dest as u64;
        ih_override as *const () as usize
    } else {
        dest
    }
}

/// Exact dlpi_name filter; empty string selects the main executable.
#[no_mangle]
pub unsafe extern "C" fn ih_got_find(m: *const c_char, name: *const c_char, out: *mut Slot) -> i32 {
    if m.is_null() || name.is_null() || out.is_null() {
        return -22;
    }
    *out = ptr::null_mut();
    #[cfg(target_os = "linux")]
    return got::find(m, name, out);
    #[cfg(target_os = "macos")]
    return engine::got::DARWIN_FIND;
}

#[no_mangle]
pub unsafe extern "C" fn ih_got_attach(slot: Slot, opts: *const Options, out: *mut Handle) -> i32 {
    if opts.is_null() || out.is_null() {
        return -22;
    }
    *out = ptr::null_mut();
    pointer_perms(slot as usize)
        .and_then(|_| {
            attach(
                (*slot.cast::<AtomicPtr<c_void>>()).load(Acquire) as usize,
                slot as usize,
                opts,
                out,
            )
        })
        .unwrap_or_else(|e| e)
}

/// Cold-plane pointer substitution for an embedding-resolved GOT/data slot.
/// Replacement and original functions are owned by the embedding application.
#[no_mangle]
pub unsafe extern "C" fn ih_pointer_replace(slot: Slot, from: Pointer, to: Pointer) -> i32 {
    let at = slot as usize;
    pointer_perms(at)
        .and_then(|ro| replace(at, from as usize, to as usize, ro, false))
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
