#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]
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

// Only for ABI-compatible code pointers with the indicated signature.
macro_rules! function_ptr {
    ($p:expr, $ty:ty) => {
        core::mem::transmute::<*mut (), $ty>($p)
    };
}

#[cfg(target_os = "linux")]
mod got;

#[cfg_attr(target_os = "macos", path = "darwin.rs")]
#[cfg_attr(target_os = "linux", path = "linux.rs")]
mod os;

const ARM: bool = cfg!(target_arch = "aarch64");
const MACHINE: u16 = if ARM { abi::EM_AARCH64 } else { abi::EM_X86_64 };
#[cfg(target_arch = "aarch64")]
const ARM_STUB_X16_OFF: usize = 32;
#[cfg(target_arch = "aarch64")]
const ARM_STUB_X17_OFF: usize = 24;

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
pub use engine::lifecycle::{
    IH_FAST_ABI, IH_HOTPATCH, IH_INT_ONLY, IH_LIVE, IH_QUIESCENT, IH_STACK_FRAME,
};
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
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    bti: bool,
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
const _: () = assert!(core::mem::offset_of!(Site, original) == abi::SITE_ORIGINAL_OFFSET);
const _: () = {
    use core::mem::{offset_of, size_of};
    assert!(size_of::<Tls>() == return_stack::TLS_SIZE);
    assert!(offset_of!(Tls, frames) + offset_of!(Frames, saving) == return_stack::SAVE_GUARD);
    assert!(offset_of!(Frames, previous) - offset_of!(Frames, returns) == return_stack::PREVIOUS);
    assert!(registry::CAPACITY <= u16::MAX as usize);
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
    fn ih_stack_return();
    fn ih_stack_enter();
    fn ih_stack_fast_return();
    fn ih_stack_int_return();
    fn ih_stack_fast_enter();
    #[cfg(target_arch = "x86_64")]
    fn ih_stack_int_enter();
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
    // SAFETY: Caller holds the external control-plane serialization guarantee.
    let registry = &raw mut SITES;
    unsafe { &mut *registry }
}

unsafe fn find(handle: Handle) -> Result<&'static Site> {
    let (_, e) = unsafe { slots() }.find(handle as usize).map_err(errno)?;
    // SAFETY: Registry entries store valid `Site` allocations until reclamation.
    Ok(unsafe { &*(e.site as *const Site) })
}

#[no_mangle]
#[cfg_attr(target_os = "linux", link_section = "vh_patch")]
pub unsafe extern "C" fn ih_attach(target: Pointer, opts: *const Options, out: *mut Handle) -> i32 {
    unsafe { attach(target as usize, 0, opts, out) }.unwrap_or_else(|e| e)
}

unsafe fn attach(target: usize, got: usize, opts: *const Options, out: *mut Handle) -> Result<i32> {
    ensure!(
        target != 0 && !opts.is_null() && !out.is_null(),
        abi::EINVAL
    );
    // SAFETY: `out` and `opts` are validated non-null and owned by the caller.
    unsafe { *out = ptr::null_mut() };
    let o = unsafe { &*opts };
    let plan = lifecycle::plan(target, o.flags, got != 0, ARM).map_err(errno)?;
    let slots = unsafe { slots() };
    let (index, _) = slots.plan(target, got).map_err(errno)?;
    let site = unsafe { prepare(target, o, got, plan)? };
    let id = slots
        .reserve(site as usize, target, got)
        .inspect_err(|_| unsafe { release(site) })
        .map_err(errno)?;
    // Serialized reserve repeats the same plan. A pending return pins this slot.
    // SAFETY: `site` is exclusively owned before publication; `index < registry::CAPACITY`.
    let s = unsafe {
        (*site).index = index as u16;
        RETURN_SITES.get_unchecked(index).store(site, Release);
        &*site
    };
    if got != 0 {
        s.enabled.store(State::Enabled as usize, Release);
    }
    let result = unsafe { change(s, false) };
    if let Some(state) = lifecycle::published(result.is_ok(), matches!(result, Ok(0))) {
        s.enabled.store(state as usize, Release);
        unsafe { *out = id as Handle };
    } else {
        slots.take(id).map_err(errno)?;
        unsafe { release(site) };
    }
    result
}

unsafe fn toggle(handle: Handle, event: Option<Event>) -> Result<i32> {
    let s = unsafe { find(handle)? };
    let next = lifecycle::toggle(s.enabled.load(Acquire), event, s.active.load(Acquire))?;
    if next == State::Reclaimed {
        checked(unsafe { change(s, true)? })?;
        let site = unsafe { slots() }.take(handle as usize).map_err(errno)?;
        s.enabled.store(next as usize, Release);
        unsafe { release(site as *mut Site) };
    } else {
        s.enabled.store(next as usize, Release);
    }
    Ok(0)
}

#[no_mangle]
pub unsafe extern "C" fn ih_detach(handle: Handle) -> i32 {
    unsafe { toggle(handle, Some(Event::Disable)) }.unwrap_or_else(|e| e)
}

#[no_mangle]
pub unsafe extern "C" fn ih_enable(handle: Handle) -> i32 {
    unsafe { toggle(handle, Some(Event::Enable)) }.unwrap_or_else(|e| e)
}

/// Temporarily mask all maskable Linux signals while patching non-atomic live text,
/// unconditionally restoring the caller's original signal mask on exit.
unsafe fn with_signal_guard<T>(masked: bool, body: impl FnOnce() -> Result<T>) -> Result<T> {
    let mut old = 0u64;
    if masked {
        unsafe { os::mask_signals(&mut old)? };
    }
    let result = body();
    if masked {
        unsafe { os::restore_signals(old) };
    }
    result
}

// Linker boundaries include function tails and padding. Rounding the target
// outwards makes overlap equivalent to rounding the execution range as well.
#[cfg(target_os = "linux")]
global_asm!(
    ".hidden __start_vh_patch, __stop_vh_patch",
    ".pushsection vh_patch,\"ax\"",
    ".balign {page}", ".popsection",
    page = const if ARM { 65536 } else { 4096 },
);
unsafe extern "C" {
    #[cfg_attr(target_os = "linux", link_name = "__start_vh_patch")]
    #[cfg_attr(target_os = "macos", link_name = "\x01section$start$__TEXT$__text")]
    static EXEC_LO: u8;
    #[cfg_attr(target_os = "linux", link_name = "__stop_vh_patch")]
    #[cfg_attr(target_os = "macos", link_name = "\x01section$end$__TEXT$__text")]
    static EXEC_HI: u8;
}

fn protection(at: usize, len: usize, flags: usize, page: usize) -> Result<abi::VerifiedProtect> {
    let (lo, hi) = (&raw const EXEC_LO as usize, &raw const EXEC_HI as usize);
    abi::VerifiedProtect::new(at, len, flags, lo, hi, page).ok_or(abi::EACCES)
}

fn preflight(at: usize, len: usize, page: usize) -> Result<()> {
    let (lo, hi) = (&raw const EXEC_LO as usize, &raw const EXEC_HI as usize);
    ensure!(abi::page_disjoint(at, len, lo, hi, page), abi::EACCES);
    Ok(())
}

// Err means no code was changed. Ok retains the result of restoring RX.
#[inline(always)]
unsafe fn change(s: &Site, restore: bool) -> Result<i32> {
    let Some(p) = &s.patch else {
        let (from, to) = engine::got::exchange(s.target, s.code, restore);
        return unsafe { replace(s.got_slot, from, to, s.relro, restore) };
    };
    unsafe { patch_text(s, p, restore) }
}

unsafe fn patch_text(s: &Site, p: &patch::Patch, restore: bool) -> Result<i32> {
    preflight(p.at, p.len, s.page)?;
    let hot = !restore && s.plan.hotpatch;
    let n = if hot { 5 } else { p.len };
    let buf = patch::replacement(p, restore, ARM);
    let bytes = buf.get(..n).ok_or(abi::EINVAL)?;
    let atomic = !ARM && p.len <= 8 && (p.at & 7) + p.len <= 8 && !hot;
    let word = if atomic {
        // SAFETY: Target text page is readable and `p.at & !7` is 8-byte aligned.
        let current = unsafe { (*((p.at & !7) as *const AtomicU64)).load(SeqCst) };
        Some(patch::qword(p, current, restore).map_err(errno)?)
    } else {
        None
    };
    let commit = || unsafe { commit_text(s, p, bytes, word, restore) };
    let masked = !restore && s.plan.quiescent_live;
    unsafe {
        with_signal_guard(masked, || {
            if !masked || lifecycle::live_quiescent(s.plan.live, os::single_threaded(), true) {
                return commit();
            }
            #[cfg(target_os = "linux")]
            return os::with_quiesced_threads(p.at, p.at + p.len, commit);
            #[cfg(not(target_os = "linux"))]
            Err(abi::EOPNOTSUPP)
        })
    }
}

// Prepare both requests and all dynamic symbols before removing execute.
// Keep the entire writable interval inside the linker-bounded text section.
#[inline(never)]
#[cfg_attr(target_os = "linux", link_section = "vh_patch")]
unsafe fn commit_text(
    s: &Site,
    p: &patch::Patch,
    bytes: &[u8],
    word: Option<u64>,
    restore: bool,
) -> Result<i32> {
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    let vm = os::Vm(s.bti);
    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
    let vm = os::vm()?;
    let plan = |flags| protection(p.at, p.len, flags, s.page);
    let write = plan(abi::text_write(s.plan.live, restore))?;
    let rx = plan(abi::RX)?;
    checked(unsafe { vm.protect(write) })?;
    if let Some(word) = word {
        let at = (p.at & !7) as *const AtomicU64;
        // SAFETY: `p.at..p.at+p.len` lies inside an aligned 8-byte writable text qword.
        unsafe { (*at).store(word, SeqCst) };
    } else if ARM && !restore {
        // SAFETY: AArch64 instructions are 4-byte aligned and writable under `prot`.
        unsafe { (*(p.at as *const AtomicU32)).store(p.word, SeqCst) };
    } else {
        // SAFETY: Caller ensured quiescence or single-threaded masked-signal execution.
        for (i, v) in bytes.iter().enumerate() {
            unsafe { ptr::write_volatile((p.at + i) as *mut u8, *v) };
        }
        if !restore && s.plan.hotpatch {
            core::sync::atomic::fence(SeqCst);
            // SAFETY: 2-byte short jump publishes the already-written 5-byte prologue entry.
            unsafe { (*(s.target as *const AtomicU16)).store(engine::hotpatch::JUMP, SeqCst) };
        }
    }
    unsafe {
        vm.flush(p.at, p.at + p.len);
        Ok(vm.protect(rx))
    }
}

#[no_mangle]
#[cfg_attr(target_os = "linux", link_section = "vh_patch")]
pub unsafe extern "C" fn ih_reclaim_quiescent(handle: Handle) -> i32 {
    unsafe { toggle(handle, None) }.unwrap_or_else(|e| e)
}

unsafe fn release(s: *mut Site) {
    // SAFETY: `s` was allocated by `alloc_site_pages` and is no longer referenced.
    unsafe {
        os::unmap((*s).code, (*s).page);
        os::unmap(s as usize, (*s).page);
    }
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

fn load_callback(slot: &AtomicPtr<()>) -> Option<Callback> {
    let raw = slot.load(Acquire);
    // SAFETY: `slot` only ever stores null or a `Callback` function pointer from `callback_ptr`.
    unsafe { function_ptr!(raw, Option<Callback>) }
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
    if s.pac {
        let sp = if s.plan.stack_frame {
            _sp.wrapping_sub(abi::STACK_FRAME_BYTES)
        } else {
            _sp
        };
        if pc == unsafe { sign(s.stub, sp) } {
            return true;
        }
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
    unsafe { c.as_mut() }.map_or(pc, |c| resolve_return_pc(pc, min_sp, c))
}

#[no_mangle]
pub unsafe extern "C" fn ih_set_leave(handle: Handle, leave: Option<Callback>) -> i32 {
    unsafe { find(handle) }
        .and_then(|s| {
            unsafe { check_leave(leave)? };
            s.leave.store(callback_ptr(leave), Release);
            Ok(0)
        })
        .unwrap_or_else(|e| e)
}

unsafe fn check_leave(_leave: Option<Callback>) -> Result<()> {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    if _leave.is_some() {
        return os::check_leave();
    }
    Ok(())
}

unsafe fn page_size() -> Result<usize> {
    let page = unsafe { os::page_size()? };
    ensure!(layout::valid_page(page), abi::EOPNOTSUPP);
    Ok(page)
}

#[cfg(target_arch = "x86_64")]
fn init_xsave_mask() {
    let c = core::arch::x86_64::__cpuid(1);
    let xcr0 = if abi::osxsave(c.ecx) {
        // SAFETY: OSXSAVE bit in CPUID leaf 1 guarantees XGETBV is supported.
        unsafe { core::arch::x86_64::_xgetbv(0) as u32 }
    } else {
        0
    };
    IH_XSAVE_MASK.store(abi::xsave_mask(c.ecx, xcr0), Release);
}

unsafe fn alloc_site_pages(plan: &Plan, page: usize) -> Result<(usize, *mut Site)> {
    let (candidates, count) = unsafe { os::candidates(plan.start, plan.window, page)? };
    let code = candidates
        .into_iter()
        .take(count)
        .find_map(|a| unsafe { os::map(a, page, true) }.ok())
        .ok_or(abi::ENOMEM)?;
    let data =
        unsafe { os::map(0, page, false) }.inspect_err(|_| unsafe { os::unmap(code, page) })?;
    Ok((code, data as *mut Site))
}

unsafe fn prepare(target: usize, o: &Options, got_slot: usize, plan: Plan) -> Result<*mut Site> {
    #[cfg(target_arch = "x86_64")]
    init_xsave_mask();
    unsafe { check_leave(o.leave)? };
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let offset = if plan.stack_frame {
        abi::RETURN_PC
    } else {
        unsafe { ih_return_offset() }
    };
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let offset = abi::RETURN_PC;
    let stub = if plan.stack_frame {
        dispatcher!(
            plan.mode,
            ih_stack_return,
            ih_stack_fast_return,
            ih_stack_int_return
        ) + offset
    } else {
        dispatcher!(plan.mode, ih_return, ih_fast_return, ih_int_return) + offset
    };
    let relro = got_slot != 0 && unsafe { pointer_perms(got_slot)? };
    let page = unsafe { page_size()? };
    if got_slot == 0 {
        preflight(target, 1, page)?;
    }
    let vm = os::vm()?;
    let (code, s) = unsafe { alloc_site_pages(&plan, page)? };
    // SAFETY: `s` points to a fresh page-aligned anonymous RW allocation.
    unsafe {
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
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            bti: false,
            relro,
            stub,
            bias: if plan.stack_frame {
                0
            } else {
                return_stack::bias(offset)
            },
            plan,
            got_slot,
        });
    }
    unsafe { build_trampoline(&mut *s) }
        .and_then(|_| checked(unsafe { vm.protect(protection(code, page, abi::RX, page)?) }))
        .inspect_err(|_| unsafe { release(s) })?;
    unsafe { vm.flush(code, code + page) };
    Ok(s)
}

unsafe fn build_trampoline(s: &mut Site) -> Result<()> {
    let result = unsafe { synthesize(s) };
    if cfg!(target_os = "linux")
        && result == Err(abi::EOPNOTSUPP)
        && s.plan.live
        && !s.plan.hotpatch
        && s.got_slot == 0
    {
        s.plan.quiescent_live = true;
        return unsafe { synthesize(s) };
    }
    result
}

#[cfg(target_arch = "aarch64")]
macro_rules! pac {
    ($name:ident,$op:literal) => {
        unsafe fn $name(mut address: usize, sp: usize) -> usize {
            unsafe {
                core::arch::asm!(
                    ".arch_extension pauth",
                    concat!($op, " {address}, {sp}"),
                    address = inout(reg) address,
                    sp = in(reg) sp,
                    options(nostack, preserves_flags)
                );
            }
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
    // SAFETY: `s.code` is an exclusive RW page of `s.page` bytes; `plan.start..+window` is readable RX text.
    let bytes = unsafe { core::slice::from_raw_parts_mut(s.code as *mut u8, s.page) };
    let source = unsafe { from_raw_parts(s.plan.start as *const u8, s.plan.window) };
    s.patch = patch::synthesize(&page, bytes, source).map_err(errno)?;
    // Keep the original attribute even across retries of a failed RX restore.
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    if let Some(p) = &s.patch {
        s.bti = unsafe { os::bti(p.at)? };
    }
    #[cfg(target_arch = "aarch64")]
    if s.patch.as_ref().is_some_and(|p| p.pac) {
        s.pac = unsafe { os::pac()? };
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(target_os = "linux", no_mangle)]
unsafe extern "C" fn ih_dispatch(site: *mut Site, r: *mut [u64; 16]) -> usize {
    let sp = r as usize + abi::FRAME_X86;
    let mut storage = MaybeUninit::uninit();
    let c = unsafe { context(&mut storage) };
    let regs = unsafe { &mut *r };
    // TLS-carrier ih_return enters with rsp = entry_sp + 8; ih_stack_return pops rbp to entry_sp.
    abi::intel_context(c, *regs, sp as u64, site.is_null());
    let mut sf = [0usize; 2];
    let dest = unsafe {
        route(
            site,
            c,
            sp as *mut usize,
            &mut regs[abi::X86_CARRIER],
            &mut sf,
        )
    };
    let Some(dest) = dest else {
        regs[abi::X86_RESULT] = c.override_value;
        return ih_override as *const () as usize;
    };
    if abi::is_stack_return(site as usize) {
        return ih_override as *const () as usize;
    }
    if sf[0] != 0 {
        // SAFETY: `[sp - 24..sp)` lies inside the 128-byte SysV red zone reserved by `ih_entry`.
        unsafe {
            ((sp - 8) as *mut u64).write(regs[9]);
            ((sp - 16) as *mut usize).write(sf[1]);
            ((sp - 24) as *mut usize).write(sf[0]);
        }
        regs[9] = (sp - 8) as u64;
        return ih_stack_enter as *const () as usize;
    }
    dest
}

// Volatile writes keep the integer path independent of SIMD and host memset.
#[inline(always)]
unsafe fn context(storage: &mut MaybeUninit<Context>) -> &mut Context {
    let p = storage.as_mut_ptr().cast::<u64>();
    for i in 0..core::mem::size_of::<Context>() / 8 {
        unsafe { ptr::write_volatile(p.add(i), 0) };
    }
    unsafe { storage.assume_init_mut() }
}

#[cfg_attr(target_os = "linux", no_mangle)]
unsafe extern "C" fn ih_dispatch_fast(
    s: *mut Site,
    r: *mut u64,
    mut v: u64,
    fp: u64,
    #[cfg(target_arch = "aarch64")] out: *mut [usize; 2],
) -> Transfer {
    let mut storage = MaybeUninit::uninit();
    let c = unsafe { context(&mut storage) };
    let raw = s as usize;
    let entry = !abi::is_return(raw);
    let stack_ret = abi::is_stack_return(raw);
    let vector = ARM && entry && unsafe { (*s).plan.mode } == IH_FAST_ABI;
    let (n, index, _) = abi::fast_frame(ARM, entry, vector);
    let offset = abi::fast_sp_offset(ARM, entry, vector, stack_ret);
    let ret = r.wrapping_add(abi::FAST_LINK).cast();
    let sp = r as usize + offset;
    for i in 0..n {
        unsafe { c.args.as_mut_ptr().add(i).write_volatile(*r.add(i)) };
    }
    c.sp = sp as u64;
    let (fp_reg, sp_reg) = abi::fast_gpr(ARM);
    unsafe {
        ptr::write_volatile(&mut c.gpr[fp_reg], fp);
        ptr::write_volatile(&mut c.gpr[sp_reg], sp as u64);
    }
    let result = unsafe { r.add(index) };
    c.retval = unsafe { *result };
    let mut sf = [0usize; 2];
    let dest = unsafe { route(s, c, ret, &mut v, &mut sf) }.unwrap_or_else(|| {
        unsafe { *result = c.override_value };
        #[cfg(target_arch = "aarch64")]
        if unsafe { (*s).pac } {
            unsafe { *ret = authenticate(*ret, sp) };
        }
        ih_fast_override as *const () as usize
    });
    let dest = if sf[0] != 0 {
        unsafe {
            prepare_fast_stack(
                s,
                sp,
                ret,
                sf,
                #[cfg(target_arch = "aarch64")]
                out,
            )
        }
    } else {
        dest
    };
    Transfer { dest, carrier: v }
}

#[inline(always)]
unsafe fn prepare_fast_stack(
    s: *mut Site,
    sp: usize,
    _ret: *mut usize,
    sf: [usize; 2],
    #[cfg(target_arch = "aarch64")] out: *mut [usize; 2],
) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        let _ = _ret;
        // SAFETY: `[sp - 8]` is the alignment slot reserved by `ih_fast_entry`/`ih_int_entry`.
        unsafe { ((sp - 8) as *mut usize).write(sf[0]) };
        if unsafe { (*s).plan.mode } == IH_INT_ONLY {
            ih_stack_int_enter as *const () as usize
        } else {
            ih_stack_fast_enter as *const () as usize
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = (s, sp);
        // SAFETY: `out` points to the 16-byte stack scratch slot in `ih_bridge`.
        unsafe { out.write(sf) };
        if unsafe { (*s).pac } {
            unsafe { *_ret = authenticate(*_ret, sp) };
        }
        ih_stack_fast_enter as *const () as usize
    }
}

#[inline(always)]
unsafe fn pop_frames(
    tls: &Tls,
    c: &mut Context,
    p: &mut u64,
    depth: &mut usize,
    entry_sp: usize,
    returning: bool,
) -> Option<usize> {
    let base = unsafe { (*tls.frames.get()).returns.as_ptr() } as usize;
    while let Some((idx, saved)) = unsafe { &*tls.frames.get() }.peek_top(*depth) {
        let s = unsafe { &*RETURN_SITES.get_unchecked(idx as usize).load(Acquire) };
        let tls_owns = base.wrapping_add(*depth * 8).wrapping_sub(8) == *p as usize;
        let owns =
            return_stack::owns_frame(s.plan.stack_frame, returning, saved, entry_sp, tls_owns);
        let Some((f, resume)) =
            unsafe { &*tls.frames.get() }.top(*depth, entry_sp, returning, owns)
        else {
            break;
        };
        let destination = f.pc.wrapping_add(s.bias);
        if resume {
            c.ip = s.target as u64;
            c.sp = f.sp as u64;
            if !s.plan.stack_frame {
                *p = f.carrier as u64;
            }
            if let Some(cb) = load_callback(&s.leave) {
                tls.guard.store(destination.max(1), Release);
                unsafe { cb(c, s.user) };
                tls.guard.store(1, Release);
            }
        }
        let _ = tls.depth.try_update(AcqRel, Acquire, release_step);
        s.active.fetch_sub(1, Release);
        if resume {
            return Some(destination);
        }
        *depth -= 1;
    }
    None
}

#[inline(always)]
unsafe fn reserve_leave(
    tls: &Tls,
    s: &Site,
    depth: usize,
    entry_sp: usize,
    r: *mut usize,
    p: &mut u64,
    sf: &mut [usize; 2],
) -> bool {
    let Some(next) = reserve_step(depth) else {
        return false;
    };
    let (caller, stub) = (unsafe { *r }, s.stub);
    #[cfg(target_arch = "aarch64")]
    let (caller, stub) = if s.pac {
        let sign_sp = if s.plan.stack_frame {
            entry_sp.wrapping_sub(abi::STACK_FRAME_BYTES)
        } else {
            entry_sp
        };
        unsafe { (authenticate(caller, entry_sp), sign(stub, sign_sp)) }
    } else {
        (caller, stub)
    };
    // A signal handler may resolve any frame below the published depth.
    unsafe {
        (*tls.frames.get()).save(depth, s.index, entry_sp, caller, *p as usize, s.bias);
    }
    tls.depth.store(next, Release);
    if s.plan.stack_frame {
        *sf = [s.original, stub];
    } else {
        let base = unsafe { (*tls.frames.get()).returns.as_ptr() } as usize;
        *p = (base + depth * 8) as u64;
        unsafe { *r = stub };
    }
    true
}

#[inline(always)]
unsafe fn route(
    s: *mut Site,
    c: &mut Context,
    r: *mut usize,
    p: &mut u64,
    sf: &mut [usize; 2],
) -> Option<usize> {
    let tls = unsafe { &*ih_tls_address().cast::<Tls>() };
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
    let returning = abi::is_return(s as usize);
    if !returning && !return_stack::enter(unsafe { (*s).enabled.load(Acquire) }, guard) {
        return Some(unsafe { (*s).original });
    }
    let entry_sp = c.sp as usize;
    let mut depth = tls.depth.load(Acquire);
    if let Some(dest) = unsafe { pop_frames(tls, c, p, &mut depth, entry_sp, returning) } {
        return Some(dest);
    }
    let s = unsafe { &*s };
    s.active.fetch_add(1, AcqRel);
    c.ip = s.target as u64;
    for cb in [s.entry, s.replace].into_iter().flatten() {
        tls.guard.store(ENTRY_GUARD, Release);
        unsafe { cb(c, s.user) };
        tls.guard.store(1, Release);
    }
    let original = (c.overridden == 0).then_some(s.original);
    if original.is_some()
        && !s.leave.load(Acquire).is_null()
        && unsafe { reserve_leave(tls, s, depth, entry_sp, r, p, sf) }
    {
        return original;
    }
    s.active.fetch_sub(1, Release);
    original
}

#[cfg(target_arch = "aarch64")]
#[cfg_attr(target_os = "linux", no_mangle)]
unsafe extern "C" fn ih_dispatch(site: *mut Site, r: *mut abi::Registers) -> Transfer {
    let sp = r as usize + abi::FRAME_ARM;
    let regs = unsafe { &mut *r };
    let mut storage = MaybeUninit::uninit();
    let c = unsafe { context(&mut storage) };
    for i in 0..8 {
        unsafe { ptr::write_volatile(c.args.as_mut_ptr().add(i), regs.x[i]) };
    }
    c.retval = regs.x[0];
    c.sp = sp as u64;
    c.flags = regs.flags;
    // Keep snapshots independent of host memcpy, which may itself be hooked.
    for i in 0..31 {
        unsafe { ptr::write_volatile(c.gpr.as_mut_ptr().add(i), regs.x[i]) };
    }
    // SAFETY: Per-site entry stub spilled original x16/x17 at `[sp - 32]` and `[sp - 24]`.
    c.gpr[16] = unsafe { *((sp - ARM_STUB_X16_OFF) as *const u64) };
    c.gpr[17] = unsafe { *((sp - ARM_STUB_X17_OFF) as *const u64) };
    c.gpr[31] = sp as u64;
    let link = unsafe { regs.x.as_mut_ptr().add(abi::ARM_LINK) }.cast();
    let mut sf = [0usize; 2];
    let dest = unsafe { route(site, c, link, &mut regs.x[abi::ARM_CARRIER], &mut sf) };
    let Some(dest) = dest else {
        regs.x[0] = c.override_value;
        if unsafe { (*site).pac } {
            regs.x[30] = unsafe { authenticate(regs.x[30] as usize, sp) } as u64;
        }
        return Transfer {
            dest: ih_override as *const () as usize,
            carrier: 0,
        };
    };
    if abi::is_return(site as usize) {
        regs.x[30] = dest as u64;
        Transfer {
            dest: ih_override as *const () as usize,
            carrier: 0,
        }
    } else if sf[0] != 0 {
        if unsafe { (*site).pac } {
            regs.x[30] = unsafe { authenticate(regs.x[30] as usize, sp) } as u64;
        }
        // SAFETY: `[sp - 16]` is the unused stub x30 spill slot above `ih_entry`'s frame.
        unsafe { ((sp - 16) as *mut usize).write(sf[0]) };
        Transfer {
            dest: ih_stack_enter as *const () as usize,
            carrier: sf[1] as u64,
        }
    } else {
        Transfer { dest, carrier: 0 }
    }
}

/// Exact dlpi_name filter; empty string selects the main executable.
#[no_mangle]
pub unsafe extern "C" fn ih_got_find(m: *const c_char, name: *const c_char, out: *mut Slot) -> i32 {
    if m.is_null() || name.is_null() || out.is_null() {
        return abi::EINVAL;
    }
    unsafe { *out = ptr::null_mut() };
    #[cfg(target_os = "linux")]
    return unsafe { got::find(m, name, out) };
    #[cfg(target_os = "macos")]
    return engine::got::DARWIN_FIND;
}

#[no_mangle]
pub unsafe extern "C" fn ih_got_attach(slot: Slot, opts: *const Options, out: *mut Handle) -> i32 {
    if opts.is_null() || out.is_null() {
        return abi::EINVAL;
    }
    unsafe { *out = ptr::null_mut() };
    unsafe { pointer_perms(slot as usize) }
        .and_then(|_| {
            let target = unsafe { (*slot.cast::<AtomicPtr<c_void>>()).load(Acquire) } as usize;
            unsafe { attach(target, slot as usize, opts, out) }
        })
        .unwrap_or_else(|e| e)
}

/// Cold-plane pointer substitution for an embedding-resolved GOT/data slot.
/// Replacement and original functions are owned by the embedding application.
#[no_mangle]
pub unsafe extern "C" fn ih_pointer_replace(slot: Slot, from: Pointer, to: Pointer) -> i32 {
    let at = slot as usize;
    unsafe { pointer_perms(at) }
        .and_then(|ro| unsafe { replace(at, from as usize, to as usize, ro, false) })
        .unwrap_or_else(|e| e)
}

unsafe fn pointer_perms(addr: usize) -> Result<bool> {
    ensure!(engine::got::valid_slot(addr), abi::EINVAL);
    abi::slot_write(unsafe { os::perms(addr, 8)? }).map_err(errno)
}

unsafe fn replace(at: usize, from: usize, to: usize, ro: bool, retry: bool) -> Result<i32> {
    use engine::got::{exchange_result, slot_action, SlotAction};
    // SAFETY: Caller validated `at` via `pointer_perms` as an aligned, mapped slot.
    let pointer = unsafe { &*(at as *const AtomicUsize) };
    let page = unsafe { page_size()? };
    let vm = os::vm()?;
    let rw = protection(at, 8, abi::RW, page)?;
    let read = protection(at, 8, abi::READ, page)?;
    let protect = |plan| if ro { unsafe { vm.protect(plan) } } else { 0 };
    match slot_action(pointer.load(Acquire), from, to, retry) {
        SlotAction::Reject => Err(abi::EEXIST),
        SlotAction::RestoreOnly => Ok(protect(read)),
        SlotAction::Exchange => {
            checked(protect(rw))?;
            let written = pointer.compare_exchange(from, to, SeqCst, Acquire).is_ok();
            exchange_result(written, protect(read))
        }
    }
}
