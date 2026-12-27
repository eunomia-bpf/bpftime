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
use core::sync::atomic::{Ordering::*, *};
use core::{arch::global_asm, cell::UnsafeCell, ffi::*, marker::PhantomData, mem::MaybeUninit};
use core::{num::NonZeroUsize, ptr, slice::from_raw_parts, slice::from_raw_parts_mut};
use engine::{abi, layout, lifecycle, lifecycle::*, patch, registry, return_stack::*};
pub mod engine;

// Keep validation ahead of publication and preserve the original errno.
macro_rules! ensure {
    ($ok:expr, $e:expr) => {
        if !$ok {
            return Err($e);
        }
    };
}
macro_rules! dispatcher {
    ($m:expr, $($f:ident),*) => { abi::select($m, $($f as *const () as usize),*) };
}
// Only for ABI-compatible code pointers with the indicated signature.
macro_rules! function_ptr {
    ($p:expr, $ty:ty) => {
        core::mem::transmute::<*mut (), $ty>($p)
    };
}
macro_rules! extern_fns {
    ($($f:ident)*) => { unsafe extern "C" { $(fn $f();)* } };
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
    unsafe { ih_unreachable_panic() }
}

pub use engine::lifecycle::{
    IH_FAST_ABI, IH_HOTPATCH, IH_INT_ONLY, IH_LIVE, IH_QUIESCENT, IH_STACK_FRAME,
};
pub use engine::{abi::Context, x86};

pub type Callback = unsafe extern "C" fn(*mut Context, Ptr);
type Ptr = *mut c_void;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Options {
    pub entry: Option<Callback>,
    pub leave: Option<Callback>,
    pub replace: Option<Callback>,
    pub user: Ptr,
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
    arm: (bool, bool),
    plan: Plan,
    opts: Options,
    leave: AtomicPtr<()>,
    index: u16,
    patch: Option<patch::Patch>,
}

type Slot = *mut Ptr;
// Handles encode registry generations. Only the registry can resolve a Site.
type Handle = *mut Site;
type Result<T> = core::result::Result<T, i32>;
type LeaveOut<'a> = (*mut usize, &'a mut u64, &'a mut [usize; 2]);

const _: () = {
    use core::mem::{offset_of as off, size_of};
    #[cfg(target_arch = "x86_64")]
    assert!(off!(Site, original) == abi::SITE_ORIGINAL_OFFSET);
    assert!(size_of::<Tls>() == TLS_SIZE && registry::CAPACITY <= u16::MAX as usize);
    assert!(off!(Tls, frames) + off!(Frames, saving) == SAVE_GUARD);
    assert!(off!(Frames, previous) - off!(Frames, returns) == PREVIOUS);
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
    #[cfg(ih_standalone)]
    fn ih_unreachable_panic() -> !;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn ih_return_offset() -> usize;
    fn ih_tls_address() -> Ptr;
    #[cfg(target_arch = "x86_64")]
    fn ih_stack_int_enter();
}
extern_fns! {
    ih_entry ih_return ih_override ih_fast_entry ih_fast_return ih_int_entry ih_int_return
    ih_fast_override ih_stack_return ih_stack_enter ih_stack_fast_return ih_stack_int_return ih_stack_fast_enter
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(target_os = "linux", no_mangle)]
static IH_XSAVE_MASK: AtomicU32 = AtomicU32::new(0);

/// Rust hook handler bound to immutable static state `T`.
///
/// Handlers run on the hooked thread's stack without acquiring the control lock,
/// so callbacks must not invoke control-plane methods re-entrantly while the
/// same thread is already inside a control-plane operation or signal handler.
pub trait Handler<T: Sync + 'static = ()>: 'static {
    fn on_entry(_ctx: &mut Context, _state: &'static T) {}
    fn on_leave(_ctx: &mut Context, _state: &'static T) {}
    fn on_replace(_ctx: &mut Context, _state: &'static T) {}
}
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct HookConfig {
    pub entry: bool,
    pub leave: bool,
    pub replace: bool,
    pub flags: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GotSlot(NonZeroUsize);
pub struct Hook<H: Handler<T>, T: Sync + 'static = ()>(NonZeroUsize, PhantomData<fn(H, T)>);
pub type AttachResult<H, T = ()> = core::result::Result<Hook<H, T>, (Option<Hook<H, T>>, i32)>;

impl Context {
    pub fn set_override(&mut self, value: u64) {
        (self.override_value, self.overridden) = (value, 1);
    }
}
#[allow(unused_mut)]
pub fn strip_pac(mut pc: u64) -> u64 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("hint #7", inout("x30") pc, options(nomem, nostack, preserves_flags))
    };
    pc
}
unsafe extern "C" fn cb<H: Handler<T>, T: Sync + 'static, const K: u8>(c: *mut Context, u: Ptr) {
    let (c, s) = unsafe { (&mut *c, &*u.cast::<T>()) };
    match K {
        0 => H::on_entry(c, s),
        1 => H::on_leave(c, s),
        _ => H::on_replace(c, s),
    }
}
impl<H: Handler<T>, T: Sync + 'static> Hook<H, T> {
    unsafe fn open(t: usize, got: usize, state: &'static T, c: HookConfig) -> AttachResult<H, T> {
        let o = Options {
            entry: c.entry.then_some(cb::<H, T, 0> as Callback),
            leave: c.leave.then_some(cb::<H, T, 1> as Callback),
            replace: c.replace.then_some(cb::<H, T, 2> as Callback),
            user: ptr::from_ref(state).cast_mut().cast(),
            flags: c.flags,
        };
        let mut h = ptr::null_mut();
        let rc = match got {
            0 => unsafe { ih_attach(t as Ptr, &o, &mut h) },
            g => unsafe { ih_got_attach(g as Slot, &o, &mut h) },
        };
        let hook = NonZeroUsize::new(h as usize).map(|id| Self(id, PhantomData));
        match rc {
            0 => hook.ok_or((None, abi::EINVAL)),
            _ => Err((hook, rc)),
        }
    }
    /// Attach an inline hook at `target`.
    ///
    /// # Safety
    /// - `target` must be the start of a valid instruction in mapped executable code
    ///   that remains mapped until [`Hook::reclaim_quiescent`] completes.
    /// - Under `IH_QUIESCENT`, no other thread may execute the patch window concurrently;
    ///   under `IH_LIVE`, no foreign `CLONE_VM` or suspended continuation may execute it.
    /// - `Handler` callbacks, [`Context::set_override`] values, and ABI flags
    ///   (`IH_FAST_ABI`, `IH_INT_ONLY`) must match the target's calling convention and
    ///   return type; `leave` must not be used on targets that break normal return-frame
    ///   invariants (such as `setjmp` or `vfork`).
    /// - Do not hook control-plane functions or call control-plane methods re-entrantly
    ///   from a handler running inside a control-plane operation on the same thread.
    pub unsafe fn attach(target: usize, state: &'static T, cfg: HookConfig) -> AttachResult<H, T> {
        unsafe { Self::open(target, 0, state, cfg) }
    }
    /// Attach a hook to an eagerly bound GOT function-pointer slot.
    ///
    /// # Safety
    /// - `slot` must still refer to a live, eagerly bound executable function-pointer
    ///   GOT slot (not a `GLOB_DAT` data symbol) whose owning DSO remains loaded until
    ///   [`Hook::reclaim_quiescent`] completes.
    /// - `Handler` callbacks, [`Context::set_override`] values, ABI flags
    ///   (`IH_FAST_ABI`, `IH_INT_ONLY`), `leave` usage, and non-reentrant control-plane
    ///   requirements follow the same contract as [`Hook::attach`].
    pub unsafe fn attach_got(s: GotSlot, st: &'static T, c: HookConfig) -> AttachResult<H, T> {
        unsafe { Self::open(0, s.0.get(), st, c) }
    }
    pub fn detach(&self) -> Result<()> {
        checked(unsafe { ih_detach(self.0.get() as Handle) })
    }
    pub fn enable(&self) -> Result<()> {
        checked(unsafe { ih_enable(self.0.get() as Handle) })
    }
    pub fn set_leave(&self, on: bool) -> Result<()> {
        checked(unsafe { ih_set_leave(self.0.get() as Handle, on.then_some(cb::<H, T, 1>)) })
    }
    /// Restore original code and unmap trampoline pages, returning ownership on error.
    ///
    /// # Safety
    /// No thread may be executing the patched window or trampoline page, or hold a
    /// pending return frame through this hook, and the calling thread must not already
    /// hold the non-reentrant control lock.
    pub unsafe fn reclaim_quiescent(self) -> core::result::Result<(), (Self, i32)> {
        checked(unsafe { ih_reclaim_quiescent(self.0.get() as Handle) }).map_err(|e| (self, e))
    }
}
/// Resolve an eagerly bound GOT slot for `symbol` in `module` (Linux ELF only).
///
/// # Safety
/// Caller must serialize concurrent `dlopen`/`dlclose` while this call walks
/// `_r_debug` and mapped ELF headers; the returned [`GotSlot`] is only valid
/// until its owning DSO is unloaded.
pub unsafe fn got_find(module: &CStr, symbol: &CStr) -> Result<GotSlot> {
    let mut slot = ptr::null_mut();
    checked(unsafe { ih_got_find(module.as_ptr(), symbol.as_ptr(), &mut slot) })?;
    let slot = NonZeroUsize::new(slot as usize);
    slot.map(GotSlot).ok_or(abi::EINVAL)
}

// Non-reentrant cold-plane control lock serializes registry and RELRO updates.
// Hot-path dispatch sees only immutable site data and atomics.
static RETURN_SITES: [AtomicPtr<Site>; registry::CAPACITY] =
    [const { AtomicPtr::new(ptr::null_mut()) }; registry::CAPACITY];
struct Control(AtomicBool, UnsafeCell<registry::Registry>);
unsafe impl Sync for Control {}
static CONTROL: Control = Control(AtomicBool::new(false), UnsafeCell::new(registry::INITIAL));
struct SlotGuard;
impl Drop for SlotGuard {
    fn drop(&mut self) {
        CONTROL.0.store(false, Release);
    }
}
fn slots() -> (SlotGuard, &'static mut registry::Registry) {
    while CONTROL.0.swap(true, Acquire) {
        core::hint::spin_loop();
    }
    (SlotGuard, unsafe { &mut *CONTROL.1.get() })
}
fn set_return(index: usize, site: *mut Site) {
    if let Some(slot) = RETURN_SITES.get(index) {
        slot.store(site, Release);
    }
}

#[no_mangle]
#[cfg_attr(target_os = "linux", link_section = "vh_patch")]
pub unsafe extern "C" fn ih_attach(target: Ptr, opts: *const Options, out: *mut Handle) -> i32 {
    unsafe { attach(target as usize, 0, opts, out) }.unwrap_or_else(|e| e)
}

unsafe fn attach(target: usize, got: usize, opts: *const Options, out: *mut Handle) -> Result<i32> {
    let valid = target != 0 && !opts.is_null() && !out.is_null();
    ensure!(valid, abi::EINVAL);
    // SAFETY: `out` and `opts` are validated non-null and owned by the caller.
    let o = unsafe { (*out = ptr::null_mut(), &*opts).1 };
    let plan = lifecycle::plan(target, o.flags, got != 0, ARM).map_err(errno)?;
    let (_g, reg) = slots();
    let (index, _) = reg.plan(target, got).map_err(errno)?;
    let site = unsafe { prepare(target, o, got, plan)? };
    let drop = |_: &_| unsafe { release(site) };
    let id = reg.reserve(site as usize, target, got);
    let id = id.inspect_err(drop).map_err(errno)?;
    // Serialized reserve repeats the same plan. A pending return pins this slot.
    // SAFETY: `site` is exclusively owned before publication.
    let s = unsafe { ((*site).index = index as u16, &*site).1 };
    set_return(index, site);
    if got != 0 {
        s.enabled.store(State::Enabled as usize, Release);
    }
    let result = unsafe { change(s, false) };
    if let Some(state) = lifecycle::published(result.is_ok(), matches!(result, Ok(0))) {
        s.enabled.store(state as usize, Release);
        unsafe { *out = id as Handle };
    } else {
        reg.take(id).map_err(errno)?;
        set_return(index, ptr::null_mut());
        unsafe { release(site) };
    }
    result
}

unsafe fn toggle(handle: Handle, event: Option<Event>) -> Result<i32> {
    let (_g, reg) = slots();
    let (_, e) = reg.find(handle as usize).map_err(errno)?;
    // SAFETY: `slots` lock serializes reclamation against concurrent control calls.
    let s = unsafe { &*(e.site as *const Site) };
    let next = lifecycle::toggle(s.enabled.load(Acquire), event, s.active.load(Acquire))?;
    if next == State::Reclaimed {
        checked(unsafe { change(s, true)? })?;
        let site = reg.take(handle as usize).map_err(errno)?;
        s.enabled.store(next as usize, Release);
        set_return(s.index as usize, ptr::null_mut());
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
    if !masked {
        return body();
    }
    let mut old = 0u64;
    unsafe { os::mask_signals(&mut old)? };
    let result = body();
    unsafe { os::restore_signals(old) };
    result
}

// Linker boundaries include function tails and padding. Rounding the target
// outwards makes overlap equivalent to rounding the execution range as well.
#[cfg(target_os = "linux")]
global_asm!(
    ".hidden __start_vh_patch, __stop_vh_patch\n.pushsection vh_patch,\"ax\"\n.balign {p}\n.popsection",
    p = const if ARM { 65536 } else { 4096 },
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
    let vm = os::Vm(s.arm.1);
    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
    let vm = os::vm()?;
    let plan = |flags| protection(p.at, p.len, flags, s.page);
    let write = plan(abi::text_write(s.plan.live, restore))?;
    let rx = plan(abi::RX)?;
    checked(unsafe { vm.protect(write) })?;
    if let Some(word) = word {
        // SAFETY: `p.at..p.at+p.len` lies inside an aligned 8-byte writable text qword.
        unsafe { (*((p.at & !7) as *const AtomicU64)).store(word, SeqCst) };
    } else if ARM && !restore {
        // SAFETY: AArch64 instructions are 4-byte aligned and writable under `prot`.
        unsafe { (*(p.at as *const AtomicU32)).store(p.word, SeqCst) };
    } else {
        // SAFETY: Caller ensured quiescence or single-threaded masked-signal execution.
        for (i, v) in bytes.iter().enumerate() {
            unsafe { ptr::write_volatile((p.at + i) as *mut u8, *v) };
        }
        if !restore && s.plan.hotpatch {
            fence(SeqCst);
            // SAFETY: 2-byte short jump publishes the already-written 5-byte prologue entry.
            unsafe { (*(s.target as *const AtomicU16)).store(engine::hotpatch::JUMP, SeqCst) };
        }
    }
    unsafe { (vm.flush(p.at, p.at + p.len), Ok(vm.protect(rx))).1 }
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

#[cfg(target_arch = "aarch64")]
fn sign_sp(s: &Site, sp: usize) -> usize {
    sp.wrapping_sub(s.plan.stack_frame as usize * abi::STACK_FRAME_BYTES)
}
#[cfg(target_arch = "aarch64")]
macro_rules! pac {
    ($($name:ident $op:literal),+) => { $(unsafe fn $name(mut a: usize, sp: usize) -> usize {
        unsafe { core::arch::asm!(".arch_extension pauth", concat!($op, " {0}, {1}"), inout(reg) a, in(reg) sp, options(nostack, preserves_flags)) };
        a
    })+ };
}
#[cfg(target_arch = "aarch64")]
pac!(sign "pacia", authenticate "autia");

/// Resolve a return-stub PC against the current thread's pending return frames.
/// Outside callbacks, or when `pc` does not match a pending frame at or above
/// `min_sp`, returns `pc` unchanged without updating `cursor`.
pub fn resolve_return_pc(mut pc: usize, min_sp: usize, cursor: &mut usize) -> usize {
    let tls = unsafe { &*ih_tls_address().cast::<Tls>() };
    let limit = pending_depth(tls.guard.load(Acquire), tls.depth.load(Acquire));
    let (frames, mut cur, mut hit_sp) = (unsafe { &*tls.frames.get() }, (*cursor).min(limit), None);
    while pc != 0 && cur > 0 {
        cur -= 1;
        let f = match frames.peek(cur, limit, min_sp, hit_sp) {
            Peek::Skip => continue,
            Peek::Stop => break,
            Peek::Frame(f) => f,
        };
        let slot = RETURN_SITES.get(f.site as usize);
        let site = slot.and_then(|p| unsafe { p.load(Acquire).as_ref() });
        #[cfg(target_arch = "aarch64")]
        let hit = |s: &Site| {
            pc == s.ret.0 || (s.arm.0 && pc == unsafe { sign(s.ret.0, sign_sp(s, f.sp)) })
        };
        #[cfg(not(target_arch = "aarch64"))]
        let hit = |s: &Site| pc == s.ret.0;
        if let Some(s) = site.filter(|s| hit(s)) {
            (pc, *cursor, hit_sp) = (f.pc.wrapping_add(s.ret.1), cur, Some(f.sp));
        } else if hit_sp.is_some() {
            break;
        }
    }
    pc
}

#[no_mangle]
pub unsafe extern "C" fn ih_resolve_return_pc(pc: usize, min_sp: usize, c: *mut usize) -> usize {
    let c = (c.is_aligned() && !c.is_null()).then_some(c);
    c.map_or(pc, |c| resolve_return_pc(pc, min_sp, unsafe { &mut *c }))
}

#[no_mangle]
pub unsafe extern "C" fn ih_set_leave(handle: Handle, leave: Option<Callback>) -> i32 {
    let (_g, reg) = slots();
    let go = || {
        let (_, e) = reg.find(handle as usize).map_err(errno)?;
        unsafe { check_leave(leave)? };
        let f = leave.map_or(ptr::null_mut(), |f| f as *mut ());
        unsafe { (*(e.site as *const Site)).leave.store(f, Release) };
        Ok(0)
    };
    go().unwrap_or_else(|e| e)
}

unsafe fn check_leave(_leave: Option<Callback>) -> Result<()> {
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

type Cands = ([usize; 64], usize, (usize, usize));
unsafe fn alloc_site_pages(plan: &Plan, page: usize) -> Result<(usize, *mut Site, (usize, usize))> {
    let (cand, n, rx) = unsafe { os::candidates(plan.start, plan.window, page)? };
    let ok = |a| unsafe { os::map(a, page, true) }.ok();
    let code = cand.into_iter().take(n).find_map(ok).ok_or(abi::ENOMEM)?;
    let drop = |_: &_| unsafe { os::unmap(code, page) };
    let data = unsafe { os::map(0, page, false) }.inspect_err(drop)?;
    Ok((code, data as *mut Site, rx))
}

fn auto_frame(t: usize, rx: (usize, usize), p: &mut Plan) {
    let lo = t.saturating_sub(65536).max(rx.0);
    let b = unsafe { from_raw_parts(lo as *const u8, t.saturating_add(65536).min(rx.1) - lo) };
    p.stack_frame = engine::stack_args::register_only(b, t - lo, ARM);
}

unsafe fn prepare(
    target: usize,
    o: &Options,
    got_slot: usize,
    mut plan: Plan,
) -> Result<*mut Site> {
    #[cfg(target_arch = "x86_64")]
    {
        let c = core::arch::x86_64::__cpuid(1);
        let xcr0 = abi::osxsave(c.ecx).then(|| unsafe { core::arch::x86_64::_xgetbv(0) as u32 });
        IH_XSAVE_MASK.store(abi::xsave_mask(c.ecx, xcr0.unwrap_or(0)), Release);
    }
    unsafe { check_leave(o.leave)? };
    let relro = got_slot != 0 && unsafe { pointer_perms(got_slot)? };
    let page = unsafe { page_size()? };
    if got_slot == 0 {
        protection(target, 1, abi::RW, page)?;
    }
    let (vm, (code, s, rx)) = (os::vm()?, unsafe { alloc_site_pages(&plan, page)? });
    if !plan.stack_frame && got_slot == 0 {
        auto_frame(target, rx, &mut plan);
    }
    let mut off = abi::RETURN_PC;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if !plan.stack_frame {
        off = unsafe { ih_return_offset() };
    }
    let (a, b, c) = (ih_stack_return, ih_stack_fast_return, ih_stack_int_return);
    let base = if plan.stack_frame {
        dispatcher!(plan.mode, a, b, c)
    } else {
        dispatcher!(plan.mode, ih_return, ih_fast_return, ih_int_return)
    };
    let bias = usize::from(!plan.stack_frame) * bias(off);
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
            opts: *o,
            leave: AtomicPtr::new(o.leave.map_or(ptr::null_mut(), |f| f as *mut ())),
            index: 0,
            arm: (false, false),
            got: (got_slot, relro),
            ret: (base + off, bias),
            plan,
        });
    }
    unsafe { synthesize(&mut *s, true) }
        .and_then(|_| checked(unsafe { vm.protect(protection(code, page, abi::RX, page)?) }))
        .inspect_err(|_| unsafe { release(s) })?;
    unsafe { vm.flush(code, code + page) };
    Ok(s)
}

unsafe fn synthesize(s: &mut Site, retry_live: bool) -> Result<()> {
    let page = patch::Page {
        base: s.code,
        site: s as *mut Site as u64,
        target: s.target,
        entry: dispatcher!(s.plan.mode, ih_entry, ih_fast_entry, ih_int_entry) as u64,
        machine: MACHINE,
        got: s.got.0 != 0,
        plan: s.plan,
    };
    // SAFETY: `s.code` is an exclusive RW page of `s.page` bytes; `plan.start..+window` is readable RX text.
    let bytes = unsafe { from_raw_parts_mut(s.code as *mut u8, s.page) };
    let source = unsafe { from_raw_parts(s.plan.start as *const u8, s.plan.window) };
    let res = patch::synthesize(&page, bytes, source).map_err(errno);
    let live = cfg!(target_os = "linux") && retry_live && s.plan.live && !s.plan.hotpatch;
    if live && s.got.0 == 0 && matches!(res, Err(abi::EOPNOTSUPP)) {
        s.plan.quiescent_live = true;
        return unsafe { synthesize(s, false) };
    }
    s.patch = res?;
    // Keep the original attribute even across retries of a failed RX restore.
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    if let Some(p) = &s.patch {
        s.arm.1 = unsafe { os::bti(p.at)? };
    }
    #[cfg(target_arch = "aarch64")]
    if s.patch.as_ref().is_some_and(|p| p.pac) {
        s.arm.0 = unsafe { os::pac()? };
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(target_os = "linux", no_mangle)]
unsafe extern "C" fn ih_dispatch(site: *mut Site, r: *mut [u64; 16]) -> usize {
    let (sp, mut storage, mut sf) = (r as usize + abi::FRAME_X86, MaybeUninit::uninit(), [0; 2]);
    let (c, regs) = unsafe { (context(&mut storage), &mut *r) };
    // TLS-carrier ih_return enters with rsp = entry_sp + 8; ih_stack_return pops rbp to entry_sp.
    abi::intel_context(c, *regs, sp as u64, site.is_null());
    let carrier = &mut regs[abi::X86_CARRIER];
    let dest = unsafe { route(site, c, sp as *mut usize, carrier, &mut sf) };
    let ov = ih_override as *const () as usize;
    if dest.is_none() {
        regs[abi::X86_RESULT] = c.override_value;
    }
    let Some(dest) = dest.filter(|_| !abi::is_stack_return(site as usize)) else {
        return ov;
    };
    if sf[0] != 0 {
        // SAFETY: `[sp - 24..sp)` lies inside the 128-byte SysV red zone reserved by `ih_entry`.
        unsafe { ((sp - 8) as *mut u64).write(regs[9]) };
        unsafe { ((sp - 24) as *mut [usize; 2]).write(sf) };
        regs[9] = (sp - 8) as u64;
        return ih_stack_enter as *const () as usize;
    }
    dest
}

// Volatile writes keep the integer path independent of SIMD and host memset.
#[inline(always)]
unsafe fn context(storage: &mut MaybeUninit<Context>) -> &mut Context {
    let p = storage.as_mut_ptr().cast::<u64>();
    (0..size_of::<Context>() / 8).for_each(|i| unsafe { ptr::write_volatile(p.add(i), 0) });
    unsafe { storage.assume_init_mut() }
}

#[cfg_attr(target_os = "linux", no_mangle)]
unsafe extern "C" fn ih_dispatch_fast(
    s: *mut Site,
    r: *mut u64,
    mut v: u64,
    fp: u64,
    #[cfg(target_arch = "aarch64")] out: *mut [usize; 2],
) -> abi::Transfer {
    let (mut storage, mut sf) = (MaybeUninit::uninit(), [0usize; 2]);
    let (c, e) = (
        unsafe { context(&mut storage) },
        !abi::is_return(s as usize),
    );
    let sr = abi::is_stack_return(s as usize);
    let vec = ARM && e && unsafe { (*s).plan.mode } == IH_FAST_ABI;
    let (n, index, _) = abi::fast_frame(ARM, e, vec);
    let sp = r as usize + abi::fast_sp_offset(ARM, e, vec, sr);
    let ret = r.wrapping_add(abi::FAST_LINK).cast();
    let ((fp_r, sp_r), result) = (abi::fast_gpr(ARM), unsafe { r.add(index) });
    unsafe {
        (0..n).for_each(|i| c.args.as_mut_ptr().add(i).write_volatile(*r.add(i)));
        (c.sp, c.retval) = (sp as u64, *result);
        ptr::write_volatile(&mut c.gpr[fp_r], fp);
        ptr::write_volatile(&mut c.gpr[sp_r], sp as u64);
    }
    let routed = unsafe { route(s, c, ret, &mut v, &mut sf) };
    #[cfg(target_arch = "aarch64")]
    if (routed.is_none() || sf[0] != 0) && unsafe { (*s).arm.0 } {
        unsafe { *ret = authenticate(*ret, sp) };
    }
    let mut dest = routed.unwrap_or_else(|| {
        unsafe { *result = c.override_value };
        ih_fast_override as *const () as usize
    });
    #[cfg(target_arch = "x86_64")]
    if sf[0] != 0 {
        // SAFETY: `[sp - 8]` is the alignment slot reserved by `ih_fast_entry`/`ih_int_entry`.
        unsafe { ((sp - 8) as *mut usize).write(sf[0]) };
        let f = ih_stack_fast_enter;
        dest = dispatcher!(unsafe { (*s).plan.mode }, f, f, ih_stack_int_enter);
    }
    #[cfg(target_arch = "aarch64")]
    if sf[0] != 0 {
        // SAFETY: `out` points to the 16-byte stack scratch slot in `ih_bridge`.
        unsafe { out.write(sf) };
        dest = ih_stack_fast_enter as *const () as usize;
    }
    abi::Transfer { dest, carrier: v }
}

#[inline(always)]
unsafe fn pop(t: &Tls, c: &mut Context, p: &mut u64, d: &mut usize, r: bool) -> Option<usize> {
    // SAFETY: `t.guard` is held exclusively on the current thread during `pop`.
    let (frames, sp) = (unsafe { &*t.frames.get() }, c.sp as usize);
    let base = frames.returns.as_ptr() as usize;
    while let Some((idx, saved)) = frames.peek_top(*d) {
        let s = unsafe { &*RETURN_SITES.get_unchecked(idx as usize).load(Acquire) };
        let tls_owns = base.wrapping_add(*d * 8).wrapping_sub(8) == *p as usize;
        let owns = owns_frame(s.plan.stack_frame, r, saved, sp, tls_owns);
        let Some((f, resume)) = frames.top(*d, sp, r, owns) else {
            break;
        };
        let destination = f.pc.wrapping_add(s.ret.1);
        if resume {
            (c.ip, c.sp) = (s.target as u64, f.sp as u64);
            if !s.plan.stack_frame {
                *p = f.carrier as u64;
            }
            // SAFETY: `s.leave` only ever stores null or a `Callback` pointer.
            if let Some(cb) = unsafe { function_ptr!(s.leave.load(Acquire), Option<Callback>) } {
                t.guard.store(destination.max(1), Release);
                unsafe { cb(c, s.opts.user) };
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

#[inline(always)]
unsafe fn reserve_leave(t: &Tls, s: &Site, d: usize, sp: usize, out: LeaveOut<'_>) -> bool {
    let (r, p, sf) = out;
    let Some(next) = reserve_step(d) else {
        return false;
    };
    let (caller, stub) = (unsafe { *r }, s.ret.0);
    #[cfg(target_arch = "aarch64")]
    let (caller, stub) = if s.arm.0 {
        unsafe { (authenticate(caller, sp), sign(stub, sign_sp(s, sp))) }
    } else {
        (caller, stub)
    };
    // End the mutable borrow before publishing depth to signal handlers.
    let frames = unsafe { &mut *t.frames.get() };
    frames.save(d, s.index, sp, caller, *p as usize, s.ret.1);
    let base = frames.returns.as_ptr() as usize;
    t.depth.store(next, Release);
    if s.plan.stack_frame {
        *sf = [s.original, stub];
    } else {
        *p = (base + d * 8) as u64;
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
    if !returning && !enter(unsafe { (*s).enabled.load(Acquire) }, guard) {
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
        unsafe { cb(c, s.opts.user) };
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
unsafe extern "C" fn ih_dispatch(site: *mut Site, r: *mut abi::Registers) -> abi::Transfer {
    let (sp, mut storage, mut sf) = (r as usize + abi::FRAME_ARM, MaybeUninit::uninit(), [0; 2]);
    let (regs, c) = unsafe { (&mut *r, context(&mut storage)) };
    // Keep snapshots independent of host memcpy, which may itself be hooked.
    unsafe {
        (0..31).for_each(|i| c.gpr.as_mut_ptr().add(i).write_volatile(regs.x[i]));
        (0..8).for_each(|i| c.args.as_mut_ptr().add(i).write_volatile(regs.x[i]));
        // SAFETY: Per-site entry stub spilled original x16/x17 at `[sp - 32]` and `[sp - 24]`.
        let p = sp as *const u64;
        (c.retval, c.sp, c.flags) = (regs.x[0], sp as u64, regs.flags);
        (c.gpr[16], c.gpr[17], c.gpr[31]) = (*p.sub(4), *p.sub(3), sp as u64);
    }
    let link = unsafe { regs.x.as_mut_ptr().add(abi::ARM_LINK) }.cast();
    let dest = unsafe { route(site, c, link, &mut regs.x[abi::ARM_CARRIER], &mut sf) };
    if (dest.is_none() || sf[0] != 0) && unsafe { (*site).arm.0 } {
        regs.x[30] = unsafe { authenticate(regs.x[30] as usize, sp) } as u64;
    }
    let (ov, mut carrier) = (ih_override as *const () as usize, 0);
    let dest = match dest {
        None => (regs.x[0] = c.override_value, ov).1,
        Some(d) if abi::is_return(site as usize) => (regs.x[30] = d as u64, ov).1,
        Some(_) if sf[0] != 0 => {
            // SAFETY: `[sp - 16]` is the unused stub x30 spill slot above `ih_entry`'s frame.
            unsafe { ((sp - 16) as *mut usize).write(sf[0]) };
            carrier = sf[1] as u64;
            ih_stack_enter as *const () as usize
        }
        Some(d) => d,
    };
    abi::Transfer { dest, carrier }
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
    let go = |_| unsafe {
        let t = (*slot.cast::<AtomicUsize>()).load(Acquire);
        attach(t, slot as usize, opts, out)
    };
    let r = unsafe { pointer_perms(slot as usize) }.and_then(go);
    r.unwrap_or_else(|e| e)
}

/// Cold-plane pointer substitution for an embedding-resolved GOT/data slot.
/// Replacement and original functions are owned by the embedding application.
#[no_mangle]
pub unsafe extern "C" fn ih_pointer_replace(slot: Slot, from: Ptr, to: Ptr) -> i32 {
    let _guard = slots();
    let go = |ro| unsafe { replace(slot as usize, from as usize, to as usize, ro, false) };
    let r = unsafe { pointer_perms(slot as usize) }.and_then(go);
    r.unwrap_or_else(|e| e)
}

unsafe fn pointer_perms(addr: usize) -> Result<bool> {
    ensure!(engine::got::valid_slot(addr), abi::EINVAL);
    abi::slot_write(unsafe { os::perms(addr, 8)? }).map_err(errno)
}

unsafe fn replace(at: usize, from: usize, to: usize, ro: bool, retry: bool) -> Result<i32> {
    use engine::got::{exchange_result, slot_action, SlotAction::*};
    // SAFETY: Caller validated `at` via `pointer_perms` as an aligned, mapped slot.
    let ptr = unsafe { &*(at as *const AtomicUsize) };
    let (page, vm) = (unsafe { page_size()? }, os::vm()?);
    let rw = protection(at, 8, abi::RW, page)?;
    let read = protection(at, 8, abi::READ, page)?;
    let prot = |plan| if ro { unsafe { vm.protect(plan) } } else { 0 };
    match slot_action(ptr.load(Acquire), from, to, retry) {
        Reject => Err(abi::EEXIST),
        RestoreOnly => Ok(prot(read)),
        Exchange => {
            checked(prot(rw))?;
            let ok = ptr.compare_exchange(from, to, SeqCst, Acquire).is_ok();
            exchange_result(ok, prot(read))
        }
    }
}
