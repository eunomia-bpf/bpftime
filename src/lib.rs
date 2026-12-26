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
use core::sync::atomic::{Ordering::*, *};
use core::{
    arch::global_asm, cell::UnsafeCell, ffi::*, mem::MaybeUninit, ptr, slice::from_raw_parts,
};
use engine::{abi, layout, lifecycle, patch, registry, return_stack};
pub mod engine;
use lifecycle::{Event, Plan, State};
use return_stack::{release_step, reserve_step, Frames, Peek, ENTRY_GUARD};

// Keep validation ahead of publication and preserve the original errno.
macro_rules! ensure {
    ($ok:expr, $e:expr) => {
        if !$ok {
            return Err($e);
        }
    };
}

macro_rules! dispatcher { ($m:expr, $($f:ident),*) => { abi::select($m, $($f as *const () as usize),*) }; }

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

pub type Callback = extern "C" fn(&mut Context, usize);

#[repr(C)]
#[derive(Default, Copy, Clone)]
pub struct Options {
    pub entry: Option<Callback>,
    pub leave: Option<Callback>,
    pub replace: Option<Callback>,
    pub user: usize,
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
    got: (usize, bool),
    ret: (usize, usize),
    pac: bool,
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    bti: bool,
    plan: Plan,
    opts: Options,
    leave: AtomicPtr<()>,
    index: u16,
    patch: Option<patch::Patch>,
}

/// Opaque generation-tagged handle to an installed hook site.
#[repr(transparent)]
#[derive(Default, Copy, Clone, PartialEq, Eq, Debug)]
pub struct SiteHandle(usize);

impl SiteHandle {
    pub const NONE: Self = Self(0);
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
}

type Pointer = *mut c_void;
type Slot = *mut Pointer;
// Handles encode registry generations. Only the registry can resolve a Site.
type Handle = *mut Site;
type Result<T> = core::result::Result<T, i32>;
type Cands = ([usize; 64], usize, (usize, usize));
type Target = (usize, usize, bool);

const _: () = {
    use core::mem::{offset_of, size_of};
    #[cfg(target_arch = "x86_64")]
    assert!(offset_of!(Site, original) == abi::SITE_ORIGINAL_OFFSET);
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

// Internal lock serializes control calls. Dispatch sees immutable site data
// and atomics, never the registry or the external generation token.
static RETURN_SITES: [AtomicPtr<Site>; registry::CAPACITY] =
    [const { AtomicPtr::new(ptr::null_mut()) }; registry::CAPACITY];
struct Control(AtomicBool, UnsafeCell<registry::Registry>);
unsafe impl Sync for Control {}
static SITES: Control = Control(AtomicBool::new(false), UnsafeCell::new(registry::INITIAL));

struct Defer<F: FnMut()>(F);
impl<F: FnMut()> Drop for Defer<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

fn with_sites(f: impl FnOnce(&mut registry::Registry) -> Result<i32>) -> i32 {
    while SITES.0.swap(true, Acquire) {
        core::hint::spin_loop();
    }
    let _g = Defer(|| SITES.0.store(false, Release));
    // SAFETY: `SITES.0` grants exclusive access until `_g` drops.
    f(unsafe { &mut *SITES.1.get() }).unwrap_or_else(|e| e)
}

#[cfg_attr(target_os = "linux", link_section = "vh_patch")]
pub fn attach_site(target: usize, opts: &Options, out: &mut SiteHandle) -> i32 {
    attach(target, 0, opts, &mut out.0)
}

unsafe fn c_attach(target: usize, got: usize, o: *const Options, out: *mut Handle) -> i32 {
    let (Some(o), Some(out)) = (unsafe { o.as_ref() }, unsafe { out.as_mut() }) else {
        return abi::EINVAL;
    };
    let mut id = 0;
    let rc = attach(target, got, o, &mut id);
    *out = id as Handle;
    rc
}

#[no_mangle]
#[cfg_attr(target_os = "linux", link_section = "vh_patch")]
unsafe extern "C" fn ih_attach(target: Pointer, o: *const Options, out: *mut Handle) -> i32 {
    unsafe { c_attach(target as usize, 0, o, out) }
}

fn attach(target: usize, got: usize, o: &Options, out: &mut usize) -> i32 {
    *out = 0;
    with_sites(|slots| {
        let relro = got != 0 && unsafe { pointer_perms(got)? };
        let target = if got == 0 {
            target
        } else {
            unsafe { (*(got as *const AtomicUsize)).load(Acquire) }
        };
        ensure!(target != 0, abi::EINVAL);
        let plan = lifecycle::plan(target, o.flags, got != 0, ARM).map_err(errno)?;
        let (index, _) = slots.plan(target, got).map_err(errno)?;
        let site = unsafe { prepare((target, got, relro), o, plan)? };
        let id = slots
            .reserve(site as usize, target, got)
            .inspect_err(|_| unsafe { release(site) })
            .map_err(errno)?;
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
            *out = id;
        } else {
            slots.take(id).map_err(errno)?;
            unsafe { release(site) };
        }
        result
    })
}

fn with_site(handle: usize, f: impl FnOnce(&mut registry::Registry, &Site) -> Result<i32>) -> i32 {
    with_sites(|slots| {
        let s = unsafe { &*(slots.find(handle).map_err(errno)?.1.site as *const Site) };
        f(slots, s)
    })
}

fn toggle(handle: usize, event: Option<Event>) -> i32 {
    with_site(handle, |slots, s| {
        let next = lifecycle::toggle(s.enabled.load(Acquire), event, s.active.load(Acquire))?;
        if next == State::Reclaimed {
            checked(unsafe { change(s, true)? })?;
            let site = slots.take(handle).map_err(errno)?;
            s.enabled.store(next as usize, Release);
            unsafe { release(site as *mut Site) };
        } else {
            s.enabled.store(next as usize, Release);
        }
        Ok(0)
    })
}

#[export_name = "ih_detach"]
pub extern "C" fn detach_site(handle: SiteHandle) -> i32 {
    toggle(handle.0, Some(Event::Disable))
}

#[export_name = "ih_enable"]
pub extern "C" fn enable_site(handle: SiteHandle) -> i32 {
    toggle(handle.0, Some(Event::Enable))
}

/// Temporarily mask all maskable Linux signals while patching non-atomic live text,
/// unconditionally restoring the caller's original signal mask on exit.
fn with_signal_guard<T>(masked: bool, body: impl FnOnce() -> Result<T>) -> Result<T> {
    if !masked {
        return body();
    }
    let mut old = 0u64;
    checked(unsafe { os::sigmask(abi::SIG_BLOCK, &abi::ALL_SIGNALS, &raw mut old as usize) })?;
    let _r = Defer(|| _ = unsafe { os::sigmask(abi::SIG_SETMASK, &old, 0) });
    body()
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

// Err means no code was changed. Ok retains the result of restoring RX.
#[inline(always)]
unsafe fn change(s: &Site, restore: bool) -> Result<i32> {
    let Some(p) = &s.patch else {
        let (from, to) = engine::got::exchange(s.target, s.code, restore);
        return unsafe { replace(s.got.0, from, to, s.got.1, restore) };
    };
    unsafe { patch_text(s, p, restore) }
}

unsafe fn patch_text(s: &Site, p: &patch::Patch, restore: bool) -> Result<i32> {
    protection(p.at, p.len, abi::RW, s.page)?;
    let hot = !restore && s.plan.hotpatch;
    let n = if hot { 5 } else { p.len };
    let buf = patch::replacement(p, restore, ARM);
    let bytes = buf.get(..n).ok_or(abi::EINVAL)?;
    let atomic = !ARM && p.len <= 8 && (p.at & 7) + p.len <= 8 && !hot;
    let mut word = None;
    if atomic {
        // SAFETY: Target text page is readable and `p.at & !7` is 8-byte aligned.
        let cur = unsafe { (*((p.at & !7) as *const AtomicU64)).load(SeqCst) };
        word = Some(patch::qword(p, cur, restore).map_err(errno)?);
    }
    let commit = || unsafe { commit(s, p, bytes, word, restore) };
    let masked = !restore && s.plan.quiescent_live;
    with_signal_guard(masked, || {
        if !masked || lifecycle::live_quiescent(s.plan.live, unsafe { os::single_threaded() }, true)
        {
            return commit();
        }
        #[cfg(target_os = "linux")]
        return os::with_quiesced_threads(p.at, p.at + p.len, commit);
        #[cfg(not(target_os = "linux"))]
        Err(abi::EOPNOTSUPP)
    })
}

// Prepare both requests and all dynamic symbols before removing execute.
// Keep the entire writable interval inside the linker-bounded text section.
#[inline(never)]
#[cfg_attr(target_os = "linux", link_section = "vh_patch")]
unsafe fn commit(s: &Site, p: &patch::Patch, b: &[u8], w: Option<u64>, r: bool) -> Result<i32> {
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    let vm = os::Vm(s.bti);
    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
    let vm = os::vm()?;
    let plan = |flags| protection(p.at, p.len, flags, s.page);
    let write = plan(abi::text_write(s.plan.live, r))?;
    let rx = plan(abi::RX)?;
    checked(unsafe { vm.protect(write) })?;
    if let Some(word) = w {
        // SAFETY: `p.at..p.at+p.len` lies inside an aligned 8-byte writable text qword.
        unsafe { (*((p.at & !7) as *const AtomicU64)).store(word, SeqCst) };
    } else if ARM && !r {
        // SAFETY: AArch64 instructions are 4-byte aligned and writable under `prot`.
        unsafe { (*(p.at as *const AtomicU32)).store(p.word, SeqCst) };
    } else {
        // SAFETY: Caller ensured quiescence or single-threaded masked-signal execution.
        for (i, v) in b.iter().enumerate() {
            unsafe { ptr::write_volatile((p.at + i) as *mut u8, *v) };
        }
        if !r && s.plan.hotpatch {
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

#[export_name = "ih_reclaim_quiescent"]
#[cfg_attr(target_os = "linux", link_section = "vh_patch")]
pub extern "C" fn reclaim_quiescent_site(handle: SiteHandle) -> i32 {
    toggle(handle.0, None)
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

/// Saved caller return PC of the current leave callback, or zero outside one.
#[export_name = "ih_saved_return_pc"]
pub extern "C" fn saved_return_pc() -> usize {
    match unsafe { (*ih_tls_address().cast::<Tls>()).guard.load(Acquire) } {
        1 | ENTRY_GUARD => 0,
        pc => pc,
    }
}

/// Resolve a return-stub PC against the current thread's pending return frames.
/// Outside callbacks, or when `pc` does not match a pending frame at or above
/// `min_sp`, returns `pc` unchanged without updating `cursor`.
pub fn resolve_return_pc(mut pc: usize, min_sp: usize, cursor: &mut usize) -> usize {
    let tls = unsafe { &*ih_tls_address().cast::<Tls>() };
    let limit = return_stack::pending_depth(tls.guard.load(Acquire), tls.depth.load(Acquire));
    let (frames, mut cur, mut matched) =
        (unsafe { &*tls.frames.get() }, (*cursor).min(limit), None);
    while pc != 0 && cur > 0 {
        cur -= 1;
        let f = match frames.peek(cur, limit, min_sp, matched) {
            Peek::Skip => continue,
            Peek::Stop => break,
            Peek::Frame(f) => f,
        };
        let site = RETURN_SITES
            .get(f.site as usize)
            .and_then(|p| unsafe { p.load(Acquire).as_ref() });
        #[cfg(target_arch = "aarch64")]
        let hit = |s: &Site| {
            pc == s.ret.0
                || (s.pac
                    && pc
                        == unsafe {
                            sign(
                                s.ret.0,
                                f.sp.wrapping_sub(
                                    s.plan.stack_frame as usize * abi::STACK_FRAME_BYTES,
                                ),
                            )
                        })
        };
        #[cfg(not(target_arch = "aarch64"))]
        let hit = |s: &Site| pc == s.ret.0;
        if let Some(s) = site.filter(|s| hit(s)) {
            (pc, *cursor, matched) = (f.pc.wrapping_add(s.ret.1), cur, Some(f.sp));
        } else if matched.is_some() {
            break;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if pc != 0 {
        unsafe {
            core::arch::asm!("hint #7", inout("x30") pc, options(nomem, nostack, preserves_flags))
        };
    }
    pc
}

#[no_mangle]
unsafe extern "C" fn ih_resolve_return_pc(pc: usize, min_sp: usize, c: *mut usize) -> usize {
    if !c.is_aligned() {
        return pc;
    }
    unsafe { c.as_mut() }.map_or(pc, |c| resolve_return_pc(pc, min_sp, c))
}

#[export_name = "ih_set_leave"]
pub extern "C" fn set_leave_site(handle: SiteHandle, leave: Option<Callback>) -> i32 {
    with_site(handle.0, |_, s| {
        check_leave(leave)?;
        let ptr = leave.map_or(ptr::null_mut(), |f| f as *mut ());
        s.leave.store(ptr, Release);
        Ok(0)
    })
}

fn check_leave(_leave: Option<Callback>) -> Result<()> {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    if _leave.is_some() {
        return os::check_leave();
    }
    Ok(())
}

unsafe fn page_size() -> Result<usize> {
    let p = unsafe { os::page_size()? };
    layout::valid_page(p).then_some(p).ok_or(abi::EOPNOTSUPP)
}

unsafe fn alloc_site_pages(plan: &Plan, page: usize) -> Result<(usize, *mut Site, (usize, usize))> {
    let (cand, n, rx) = unsafe { os::candidates(plan.start, plan.window, page)? };
    let ok = |a| unsafe { os::map(a, page, true) }.ok();
    let code = cand.into_iter().take(n).find_map(ok).ok_or(abi::ENOMEM)?;
    let drop = |_: &_| unsafe { os::unmap(code, page) };
    let data = unsafe { os::map(0, page, false) }.inspect_err(drop)?;
    Ok((code, data as *mut Site, rx))
}

unsafe fn prepare((at, got, ro): Target, o: &Options, mut plan: Plan) -> Result<*mut Site> {
    #[cfg(target_arch = "x86_64")]
    {
        let ecx = core::arch::x86_64::__cpuid(1).ecx;
        let xcr0 = abi::osxsave(ecx).then(|| unsafe { core::arch::x86_64::_xgetbv(0) as u32 });
        IH_XSAVE_MASK.store(abi::xsave_mask(ecx, xcr0.unwrap_or(0)), Release);
    }
    check_leave(o.leave)?;
    let page = unsafe { page_size()? };
    if got == 0 {
        protection(at, 1, abi::RW, page)?;
    }
    let vm = os::vm()?;
    let (code, s, rx) = unsafe { alloc_site_pages(&plan, page)? };
    if !plan.stack_frame && got == 0 {
        let lo = at.saturating_sub(65536).max(rx.0);
        let hi = at.saturating_add(65536).min(rx.1);
        let bytes = unsafe { from_raw_parts(lo as *const u8, hi.saturating_sub(lo)) };
        plan.stack_frame = engine::stack_args::register_only(bytes, at - lo, ARM);
    }
    let (mut off, m) = (abi::RETURN_PC, plan.mode);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if !plan.stack_frame {
        off = unsafe { ih_return_offset() };
    }
    let (sf, f) = (plan.stack_frame, ih_stack_fast_return);
    let base = if sf {
        dispatcher!(m, ih_stack_return, f, ih_stack_int_return)
    } else {
        dispatcher!(m, ih_return, ih_fast_return, ih_int_return)
    };
    let (stub, bias) = (base + off, usize::from(!sf) * return_stack::bias(off));
    // SAFETY: `s` points to a fresh page-aligned anonymous RW allocation.
    let leave = AtomicPtr::new(o.leave.map_or(ptr::null_mut(), |f| f as *mut ()));
    let site = Site {
        enabled: AtomicUsize::new(0),
        active: AtomicUsize::new(0),
        target: at,
        code,
        page,
        original: code + plan.continuation,
        got: (got, ro),
        ret: (stub, bias),
        pac: false,
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        bti: false,
        plan,
        opts: *o,
        leave,
        index: 0,
        patch: None,
    };
    unsafe { s.write(site) };
    let rx = protection(code, page, abi::RX, page)?;
    unsafe { build_trampoline(&mut *s) }
        .and_then(|_| checked(unsafe { vm.protect(rx) }))
        .inspect_err(|_| unsafe { release(s) })?;
    unsafe { vm.flush(code, code + page) };
    Ok(s)
}

unsafe fn build_trampoline(s: &mut Site) -> Result<()> {
    unsafe { synthesize(s) }.or_else(|e| {
        let retry = cfg!(target_os = "linux") && s.plan.live && !s.plan.hotpatch && s.got.0 == 0;
        ensure!(retry && e == abi::EOPNOTSUPP, e);
        s.plan.quiescent_live = true;
        unsafe { synthesize(s) }
    })
}

#[cfg(target_arch = "aarch64")]
macro_rules! pac {
    ($($name:ident => $op:literal),+) => { $(
        unsafe fn $name(mut a: usize, sp: usize) -> usize {
            unsafe { core::arch::asm!(".arch_extension pauth", concat!($op, " {0}, {1}"), inout(reg) a, in(reg) sp, options(nostack, preserves_flags)) };
            a
        }
    )+ };
}
#[cfg(target_arch = "aarch64")]
pac!(sign => "pacia", authenticate => "autia");

unsafe fn synthesize(s: &mut Site) -> Result<()> {
    let entry = dispatcher!(s.plan.mode, ih_entry, ih_fast_entry, ih_int_entry);
    let page = patch::Page {
        base: s.code,
        site: s as *mut Site as u64,
        target: s.target,
        entry: entry as u64,
        machine: MACHINE,
        got: s.got.0 != 0,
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
    let (mut sf, car) = ([0; 2], &mut regs[abi::X86_CARRIER]);
    let dest = unsafe { route(site, c, (sp as *mut usize, car, &mut sf)) };
    match dest {
        None => {
            regs[abi::X86_RESULT] = c.override_value;
            ih_override as *const () as usize
        }
        Some(_) if abi::is_stack_return(site as usize) => ih_override as *const () as usize,
        Some(_) if sf[0] != 0 => {
            // SAFETY: `[sp - 24..sp)` lies inside the 128-byte SysV red zone reserved by `ih_entry`.
            unsafe { ((sp - 24) as *mut [usize; 3]).write([sf[0], sf[1], regs[9] as usize]) };
            regs[9] = (sp - 8) as u64;
            ih_stack_enter as *const () as usize
        }
        Some(d) => d,
    }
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
    let (entry, sret) = (
        !abi::is_return(s as usize),
        abi::is_stack_return(s as usize),
    );
    let vector = ARM && entry && unsafe { (*s).plan.mode } == IH_FAST_ABI;
    let (n, index, _) = abi::fast_frame(ARM, entry, vector);
    let sp = r as usize + abi::fast_sp_offset(ARM, entry, vector, sret);
    let (ret, (fp_reg, sp_reg)) = (r.wrapping_add(abi::FAST_LINK).cast(), abi::fast_gpr(ARM));
    let result = unsafe { r.add(index) };
    unsafe {
        for i in 0..n {
            c.args.as_mut_ptr().add(i).write_volatile(*r.add(i));
        }
        (c.sp, c.retval) = (sp as u64, *result);
        ptr::write_volatile(&mut c.gpr[fp_reg], fp);
        ptr::write_volatile(&mut c.gpr[sp_reg], sp as u64);
    }
    let mut sf = [0usize; 2];
    let dest = unsafe { route(s, c, (ret, &mut v, &mut sf)) }.unwrap_or_else(|| {
        unsafe { *result = c.override_value };
        #[cfg(target_arch = "aarch64")]
        if unsafe { (*s).pac } {
            unsafe { *ret = authenticate(*ret, sp) };
        }
        ih_fast_override as *const () as usize
    });
    if sf[0] == 0 {
        return Transfer { dest, carrier: v };
    }
    #[cfg(target_arch = "x86_64")]
    let dest = {
        // SAFETY: `[sp - 8]` is the alignment slot reserved by `ih_fast_entry`/`ih_int_entry`.
        unsafe { ((sp - 8) as *mut usize).write(sf[0]) };
        let (f, i) = (ih_stack_fast_enter, ih_stack_int_enter);
        dispatcher!(unsafe { (*s).plan.mode }, f, f, i)
    };
    #[cfg(target_arch = "aarch64")]
    let dest = {
        // SAFETY: `out` points to the 16-byte stack scratch slot in `ih_bridge`.
        unsafe { out.write(sf) };
        if unsafe { (*s).pac } {
            unsafe { *ret = authenticate(*ret, sp) };
        }
        ih_stack_fast_enter as *const () as usize
    };
    Transfer { dest, carrier: v }
}

#[inline(always)]
unsafe fn pop(t: &Tls, c: &mut Context, p: &mut u64, d: &mut usize, ret: bool) -> Option<usize> {
    // SAFETY: `t.guard` is held exclusively on the current thread during `pop`.
    let (frames, sp) = (unsafe { &*t.frames.get() }, c.sp as usize);
    let base = frames.returns.as_ptr() as usize;
    while let Some((idx, saved)) = frames.peek_top(*d) {
        let s = unsafe { &*RETURN_SITES.get_unchecked(idx as usize).load(Acquire) };
        let tls_owns = base.wrapping_add(*d * 8).wrapping_sub(8) == *p as usize;
        let owns = return_stack::owns_frame(s.plan.stack_frame, ret, saved, sp, tls_owns);
        let Some((f, resume)) = frames.top(*d, sp, ret, owns) else {
            break;
        };
        let destination = f.pc.wrapping_add(s.ret.1);
        if resume {
            (c.ip, c.sp) = (s.target as u64, f.sp as u64);
            if !s.plan.stack_frame {
                *p = f.carrier as u64;
            }
            // SAFETY: `s.leave` only ever stores null or a `Callback` pointer from `cb_ptr`.
            if let Some(cb) = unsafe { function_ptr!(s.leave.load(Acquire), Option<Callback>) } {
                t.guard.store(destination.max(1), Release);
                cb(c, s.opts.user);
                t.guard.store(1, Release);
            }
        }
        let _ = t.depth.try_update(AcqRel, Acquire, release_step);
        s.active.fetch_sub(1, Release);
        if resume {
            return Some(destination);
        }
        *d -= 1;
    }
    None
}

type Link<'a> = (*mut usize, &'a mut u64, &'a mut [usize; 2]);

#[inline(always)]
unsafe fn reserve_leave(
    tls: &Tls,
    s: &Site,
    depth: usize,
    sp: usize,
    (r, p, sf): Link<'_>,
) -> bool {
    let Some(next) = reserve_step(depth) else {
        return false;
    };
    let (caller, stub) = (unsafe { *r }, s.ret.0);
    #[cfg(target_arch = "aarch64")]
    let (caller, stub) = if s.pac {
        unsafe {
            (
                authenticate(caller, sp),
                sign(
                    stub,
                    sp.wrapping_sub(s.plan.stack_frame as usize * abi::STACK_FRAME_BYTES),
                ),
            )
        }
    } else {
        (caller, stub)
    };
    // End the mutable borrow before publishing depth to signal handlers.
    let frames = unsafe { &mut *tls.frames.get() };
    frames.save(depth, s.index, sp, caller, *p as usize, s.ret.1);
    let base = frames.returns.as_ptr() as usize;
    tls.depth.store(next, Release);
    if s.plan.stack_frame {
        *sf = [s.original, stub];
    } else {
        *p = (base + depth * 8) as u64;
        unsafe { *r = stub };
    }
    true
}

#[inline(always)]
unsafe fn route(s: *mut Site, c: &mut Context, (r, p, sf): Link<'_>) -> Option<usize> {
    let tls = unsafe { &*ih_tls_address().cast::<Tls>() };
    // Publish the guard before inspecting or reserving a TLS frame. An
    // interrupt must never inspect a partially initialized reservation.
    let guard = tls.guard.swap(1, AcqRel);
    let _reset = Defer(|| tls.guard.store(guard, Release));
    let returning = abi::is_return(s as usize);
    if !returning && !return_stack::enter(unsafe { (*s).enabled.load(Acquire) }, guard) {
        return Some(unsafe { (*s).original });
    }
    let entry_sp = c.sp as usize;
    let mut depth = tls.depth.load(Acquire);
    if let Some(dest) = unsafe { pop(tls, c, p, &mut depth, returning) } {
        return Some(dest);
    }
    let s = unsafe { &*s };
    s.active.fetch_add(1, AcqRel);
    c.ip = s.target as u64;
    for cb in [s.opts.entry, s.opts.replace].into_iter().flatten() {
        tls.guard.store(ENTRY_GUARD, Release);
        cb(c, s.opts.user);
        tls.guard.store(1, Release);
    }
    let original = (c.overridden == 0).then_some(s.original);
    let returning = original.is_some() && !s.leave.load(Acquire).is_null();
    if !returning || !unsafe { reserve_leave(tls, s, depth, entry_sp, (r, p, sf)) } {
        s.active.fetch_sub(1, Release);
    }
    original
}

#[cfg(target_arch = "aarch64")]
#[cfg_attr(target_os = "linux", no_mangle)]
unsafe extern "C" fn ih_dispatch(site: *mut Site, r: *mut abi::Registers) -> Transfer {
    let sp = r as usize + abi::FRAME_ARM;
    let regs = unsafe { &mut *r };
    let mut storage = MaybeUninit::uninit();
    let c = unsafe { context(&mut storage) };
    // Keep snapshots independent of host memcpy, which may itself be hooked.
    unsafe {
        for i in 0..31 {
            if i < 8 {
                c.args.as_mut_ptr().add(i).write_volatile(regs.x[i]);
            }
            c.gpr.as_mut_ptr().add(i).write_volatile(regs.x[i]);
        }
    }
    (c.retval, c.sp, c.flags) = (regs.x[0], sp as u64, regs.flags);
    // SAFETY: Per-site entry stub spilled original x16/x17 at `[sp - 32]` and `[sp - 24]`.
    let p = sp as *const u64;
    unsafe { (c.gpr[16], c.gpr[17], c.gpr[31]) = (*p.sub(4), *p.sub(3), sp as u64) };
    let link = unsafe { regs.x.as_mut_ptr().add(abi::ARM_LINK) }.cast();
    let mut sf = [0usize; 2];
    let dest = unsafe { route(site, c, (link, &mut regs.x[abi::ARM_CARRIER], &mut sf)) };
    if (dest.is_none() || sf[0] != 0) && unsafe { (*site).pac } {
        regs.x[30] = unsafe { authenticate(regs.x[30] as usize, sp) } as u64;
    }
    let ov = ih_override as *const () as usize;
    let (dest, carrier) = match dest {
        None => {
            regs.x[0] = c.override_value;
            (ov, 0)
        }
        Some(d) if abi::is_return(site as usize) => {
            regs.x[30] = d as u64;
            (ov, 0)
        }
        Some(_) if sf[0] != 0 => {
            unsafe { ((sp - 16) as *mut usize).write(sf[0]) };
            (ih_stack_enter as *const () as usize, sf[1] as u64)
        }
        Some(d) => (d, 0),
    };
    Transfer { dest, carrier }
}

pub fn got_find(module: &CStr, name: &CStr) -> Result<usize> {
    #[cfg(target_os = "linux")]
    return got::find(module.to_bytes(), name.to_bytes());
    #[cfg(target_os = "macos")]
    return Err(engine::got::DARWIN_FIND);
}

pub fn got_attach_site(slot: usize, opts: &Options, out: &mut SiteHandle) -> i32 {
    attach(0, slot, opts, &mut out.0)
}

#[no_mangle]
unsafe extern "C" fn ih_got_find(m: *const c_char, name: *const c_char, out: *mut Slot) -> i32 {
    let (Some(out), false) = (unsafe { out.as_mut() }, m.is_null() || name.is_null()) else {
        return abi::EINVAL;
    };
    *out = ptr::null_mut();
    got_find(unsafe { CStr::from_ptr(m) }, unsafe {
        CStr::from_ptr(name)
    })
    .map_or_else(
        |e| e,
        |slot| {
            *out = slot as Slot;
            0
        },
    )
}

#[no_mangle]
unsafe extern "C" fn ih_got_attach(slot: Slot, o: *const Options, out: *mut Handle) -> i32 {
    unsafe { c_attach(0, slot as usize, o, out) }
}

#[export_name = "ih_pointer_replace"]
pub extern "C" fn pointer_replace(slot: usize, from: usize, to: usize) -> i32 {
    unsafe { pointer_perms(slot).and_then(|ro| replace(slot, from, to, ro, false)) }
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
