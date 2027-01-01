// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::patch::{insn, Helpers, Insn, PatchError, PatchError::*};
use core::{cell::UnsafeCell, ffi::*, mem::*, ops::*, ptr::NonNull, slice, sync::atomic::*};
use Ordering::*;

type Ptr = *mut c_void;
type Backend = NonNull<c_void>;
type OptPtr = Option<Backend>;
type OptBuf = Option<NonNull<u8>>;
type OptStr = Option<NonNull<c_char>>;
type BoundsFn = Option<extern "C" fn(Ptr, u64, u64) -> bool>;
// A C caller need not initialize the diagnostic slot before passing it in.
type ErrOut<'a> = Option<&'a mut MaybeUninit<OptStr>>;
type RetOut<'a> = Option<&'a mut u64>;
pub type Entry = unsafe extern "C" fn(Ptr, usize) -> u64;
type Resolve<T = u32> = Option<extern "C" fn(T) -> u64>;
pub type Helper = extern "C" fn(u64, u64, u64, u64, u64) -> u64;
pub type Lddw = (Resolve, Resolve, Resolve<u64>, Resolve, Resolve);

#[cfg(all(not(test), not(feature = "std"), panic = "abort"))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    #[cfg(not(any(debug_assertions, coverage_build)))]
    unsafe {
        __bpftime_nostd_panic_forbidden()
    }
    #[cfg(any(debug_assertions, coverage_build))]
    unsafe {
        abort()
    }
}

#[cfg(all(debug_assertions, not(test), not(feature = "std"), panic = "abort"))]
#[no_mangle]
extern "C" fn rust_eh_personality() {}

// A slot stays reserved from before initialization until its last use.
// The C owner publishes the handle and serializes destruction with all users.
struct Slot<T>(AtomicBool, UnsafeCell<T>);
// SAFETY: Only the successful claimant accesses storage. Release after the
// last access pairs with the next claim, even when a backend fails to start.
unsafe impl<T> Sync for Slot<T> {}
// Skip busy slots with a relaxed read. Only the successful exchange
// needs to acquire the previous owner's writes.
fn claim<T>(pool: &'static [Slot<T>]) -> Option<(Claim, NonNull<T>)> {
    pool.iter().find_map(|Slot(taken, storage)| {
        (!taken.load(Relaxed) && !taken.swap(true, Acquire)).then_some(())?;
        Some((Claim(taken), NonNull::new(storage.get())?))
    })
}
struct Claim(&'static AtomicBool);
impl Drop for Claim {
    fn drop(&mut self) {
        self.0.store(false, Release);
    }
}

const UNINIT_VM: MaybeUninit<Vm> = MaybeUninit::uninit();
static VMS: [Slot<MaybeUninit<Vm>>; 1024] =
    [const { Slot(AtomicBool::new(false), UnsafeCell::new(UNINIT_VM)) }; 1024];
// uBPF rejects counts >= UBPF_MAX_INSTS. Keep large copies off the host stack.
const MAX_INSNS: usize = 65_535;
const EMPTY: Insn = insn(0, 0, 0, 0);
static LARGE: [Slot<[Insn; MAX_INSNS]>; 4] =
    [const { Slot(AtomicBool::new(false), UnsafeCell::new([EMPTY; MAX_INSNS])) }; 4];

// Keep dispatch data together ahead of the cold helper table.
#[repr(C)]
pub struct Vm {
    raw: Backend,
    helpers: Helpers,
    slot: Claim,
}

// uBPF returns malloc-owned strings. Only an explicit char ** transfers ownership.
#[repr(transparent)]
struct OwnedError(NonNull<c_char>);
impl Drop for OwnedError {
    fn drop(&mut self) {
        unsafe { free(self.0.as_ptr().cast()) }
    }
}
fn cstr(text: &CStr) -> NonNull<c_char> {
    NonNull::from(text.to_bytes_with_nul()).cast()
}

extern "C" {
    #[cfg(all(
        not(test),
        not(feature = "std"),
        panic = "abort",
        not(any(debug_assertions, coverage_build))
    ))]
    fn __bpftime_nostd_panic_forbidden() -> !;
    #[cfg(all(
        not(test),
        not(feature = "std"),
        panic = "abort",
        any(debug_assertions, coverage_build)
    ))]
    fn abort() -> !;
    pub(super) fn free(ptr: Ptr);
    fn ubpf_error(fmt: NonNull<c_char>, ...) -> OptStr;
    fn ubpf_create() -> Option<Backend>;
    fn ubpf_destroy(vm: Backend);
    fn ubpf_toggle_bounds_check(vm: Backend, enabled: bool) -> bool;
    fn ubpf_register_data_bounds_check(vm: Backend, ctx: Option<Backend>, check: BoundsFn) -> i32;
    fn ubpf_set_unwind_function_index(vm: Backend, idx: u32) -> i32;
    fn ubpf_exec(vm: Backend, mem: Option<Backend>, len: usize, out: &mut u64) -> i32;
    fn ubpf_unload_code(vm: Backend);
    fn ubpf_register(vm: Backend, id: u32, name: NonNull<c_char>, func: Helper) -> i32;
    fn ubpf_load(vm: Backend, code: NonNull<Insn>, len: u32, err: &mut Option<OwnedError>) -> i32;
    fn ubpf_set_instruction_limit(vm: Backend, limit: u32, prev: Option<&mut u32>) -> i32;
    fn ubpf_set_jit_code_size(vm: Backend, size: usize) -> i32;
    fn ubpf_compile(vm: Backend, err: &mut Option<OwnedError>) -> Option<Entry>;
}

/// Owned slot-backed VM handle with the exact pointer layout of `*mut Vm`.
#[repr(transparent)]
pub struct VmHandle(NonNull<Vm>);
impl VmHandle {
    pub fn create(name: &CStr) -> Option<Self> {
        (name == Vm::NAME).then_some(())?;
        let (slot, storage) = claim(&VMS)?;
        let (raw, helpers) = (unsafe { ubpf_create() }?, Helpers::EMPTY);
        unsafe { ubpf_set_instruction_limit(raw, 1_000_000, None) };
        // The claim grants exclusive storage and moves into the initialized VM.
        unsafe { storage.cast::<Vm>().write(Vm { raw, helpers, slot }) };
        Some(Self(storage.cast()))
    }
}
static ERROR_LOG: AtomicUsize = AtomicUsize::new(0);
/// Route uBPF diagnostics into a caller-supplied log sink (e.g. runtime's shared log ring).
pub fn set_error_log(sink: fn(&[u8])) {
    ERROR_LOG.store(sink as usize, Release);
}
fn emit_log(bytes: Option<&[u8]>) {
    // SAFETY: `set_error_log` only stores valid `fn(&[u8])` addresses (or initial 0).
    let sink = unsafe { transmute::<usize, Option<fn(&[u8])>>(ERROR_LOG.load(Acquire)) };
    if let Some((log, msg)) = sink.zip(bytes.filter(|buf| !buf.is_empty())) {
        log(msg.trim_ascii_end());
    }
}
#[no_mangle]
unsafe extern "C" fn bpftime_ubpf_log(msg: OptBuf, len: usize) {
    emit_log(msg.map(|buf| unsafe { slice::from_raw_parts(buf.as_ptr(), len) }));
}
impl Deref for VmHandle {
    type Target = Vm;
    fn deref(&self) -> &Vm {
        unsafe { self.0.as_ref() }
    }
}
impl DerefMut for VmHandle {
    fn deref_mut(&mut self) -> &mut Vm {
        unsafe { self.0.as_mut() }
    }
}
impl Drop for VmHandle {
    fn drop(&mut self) {
        // Move ownership out and destroy the backend before the slot claim drops.
        unsafe { ubpf_destroy(self.0.read().raw) };
    }
}

/// # Safety: If non-null, `name` must point to a valid NUL-terminated C string.
#[no_mangle]
unsafe extern "C" fn ebpf_create(name: OptStr) -> Option<VmHandle> {
    VmHandle::create(unsafe { CStr::from_ptr(name?.as_ptr()) })
}
/// # Safety: `vm` must be null or a live `ebpf_create` handle with no concurrent users.
#[no_mangle]
unsafe extern "C" fn ebpf_destroy(_vm: Option<VmHandle>) {}

// Only an explicit char ** request requires a caller-owned, freeable copy.
fn fail(out: ErrOut, reason: Result<&str, PatchError>, rc: i32) -> i32 {
    const MISSING: &CStr = c"call to nonexistent function %.*s at PC %zu";
    let Some(slot) = out else { return rc };
    let mut num = core::fmt::NumBuffer::new();
    let (fmt, text, pc) = match reason {
        Ok(text) => (c"%.*s", text, 0),
        Err(Invalid(pc, text)) => (c"%.*s at PC %zu", text, pc),
        Err(MissingHelper(pc, id)) => (MISSING, id.format_into(&mut num), pc),
    };
    // Use the backend's own malloc-owned diagnostics for load and patch errors.
    slot.write(unsafe { ubpf_error(cstr(fmt), text.len() as i32, text.as_ptr(), pc) });
    rc
}
pub(super) fn load_bytes(vm: Option<&mut Vm>, bytes: Option<&[u8]>, out: ErrOut) -> i32 {
    // The caller's bytecode need not be aligned for Insn; decode each 8-byte word safely.
    match (vm, bytes.map(<[u8]>::as_chunks::<8>)) {
        (None, _) => fail(out, Ok("VM instance is null"), -1),
        (_, None) => fail(out, Ok("Null bytecode"), -1),
        (Some(vm), Some((words, []))) => vm.load(words.iter().copied().map(Insn::from_bytes), out),
        _ => fail(out, Ok("Length of code must be a multiple of 8"), -1),
    }
}
/// # Safety: If non-null, `vm` is exclusively owned and `code` is readable for `len` bytes.
#[no_mangle]
unsafe extern "C" fn ebpf_load(vm: Option<&mut Vm>, code: OptBuf, len: u32, out: ErrOut) -> i32 {
    let bytes = code.map(|ptr| unsafe { slice::from_raw_parts(ptr.as_ptr(), len as usize) });
    load_bytes(vm, bytes, out)
}
/// # Safety: If non-null, `vm` must be valid, `out` writable, and `mem` valid for `len` bytes.
#[no_mangle]
unsafe extern "C" fn ebpf_exec(vm: Option<&Vm>, mem: OptPtr, len: usize, out: RetOut) -> i32 {
    Option::zip(vm, out).map_or(-1, |(vm, out)| unsafe { ubpf_exec(vm.raw, mem, len, out) })
}
/// # Safety: Disabling bounds checking requires verified bytecode before execution.
#[no_mangle]
unsafe extern "C" fn ebpf_toggle_bounds_check(vm: Option<&mut Vm>, enable: bool) -> bool {
    vm.is_some_and(|vm| unsafe { ubpf_toggle_bounds_check(vm.raw, enable) })
}

type JitErr = Option<OwnedError>;
fn retry_jit(mut run: impl FnMut(usize, &mut JitErr) -> Option<Entry>) -> Option<Entry> {
    const TOO_SMALL: &CStr = c"Target buffer too small";
    // Retry only the buffer-size diagnostic, from 64 KiB through 4 MiB.
    (16..=22).find_map(|shift| {
        let mut err = None;
        let jit = run(1 << shift, &mut err);
        let grow = err.is_some_and(|msg| (unsafe { CStr::from_ptr(msg.0.as_ptr()) }) == TOO_SMALL);
        (jit.is_some() || shift == 22 || !grow).then_some(jit)
    })?
}

impl Vm {
    pub const NAME: &'static CStr = c"ubpf";
    /// Map-value loads resolve the descriptor or index before adding
    /// the signed offset from the second word of the instruction.
    pub fn set_lddw_helpers(&mut self, lddw: Lddw) {
        self.helpers.lddw = lddw;
    }
    /// Resolve the same registered slot and target used during relocation.
    pub fn helper(&self, id: Option<u32>) -> Option<(usize, usize)> {
        self.helpers.target(id)
    }
    // Slots are never reused. Replacing a helper invalidates its old slot.
    pub fn helper_slots(&self) -> &[(Option<u32>, usize)] {
        &self.helpers.slots
    }
    pub fn register(&mut self, id: u32, name: &'static CStr, func: Helper) -> i32 {
        self.helpers.register(id).map_or(-1, |(slot, target)| {
            let rc = unsafe { ubpf_register(self.raw, slot, cstr(name), func) };
            if rc == 0 {
                *target = func as usize;
                if name == c"bpf_tail_call" {
                    return unsafe { ubpf_set_unwind_function_index(self.raw, slot) };
                }
            }
            rc
        })
    }
    pub fn unload(&mut self) {
        unsafe { ubpf_unload_code(self.raw) }
    }
    /// # Safety
    /// `check` may only return `true` for `[addr, addr + len)` ranges valid for reads
    /// and writes during `exec`; admitting arbitrary addresses disables bounds safety.
    pub unsafe fn set_data_bounds_check(&mut self, check: BoundsFn) -> i32 {
        unsafe { ubpf_register_data_bounds_check(self.raw, None, check) }
    }
    /// Execute loaded bytecode on the bounds-checked interpreter.
    pub fn exec(&self, mem: &mut [u8]) -> Result<u64, i32> {
        let mut out = 0;
        let ptr = (!mem.is_empty()).then(|| NonNull::from(&mut *mem).cast());
        let rc = unsafe { ubpf_exec(self.raw, ptr, mem.len(), &mut out) };
        (rc == 0).then_some(out).ok_or(rc)
    }
    pub(super) fn load<I: ExactSizeIterator<Item = Insn>>(&mut self, code: I, out: ErrOut) -> i32 {
        let count = code.len();
        // Keep the claim alive until uBPF has copied the patched instructions.
        let (mut stack, mut held) = ([EMPTY; 256], None);
        let buf: &mut [Insn] = match count {
            0 => return fail(out, Ok("Empty program"), -22),
            1..=256 => &mut stack,
            257..=MAX_INSNS => match held.insert(claim(&LARGE)) {
                Some((_, storage)) => unsafe { storage.as_mut() },
                None => return fail(out, Ok("No large program buffer available"), -1),
            },
            _ => return fail(out, Ok("Too many instructions (max 65535)"), -1),
        };
        buf.get_mut(..count).map_or(-22, |words| {
            words.iter_mut().zip(code).for_each(|(dst, src)| *dst = src);
            if let Err(reason) = self.helpers.patch(words) {
                return fail(out, Err(reason), -22);
            }
            let (mut err, bytes) = (None, size_of_val(words) as u32);
            let rc = unsafe { ubpf_load(self.raw, NonNull::from(&*words).cast(), bytes, &mut err) };
            if let Some((slot, msg)) = out.zip(err) {
                slot.write(Some(ManuallyDrop::new(msg).0));
            }
            rc
        })
    }
    pub fn load_insns(&mut self, code: &[Insn]) -> i32 {
        self.load(code.iter().copied(), None)
    }
    // Compilation is serialized by the VM owner. It only writes the opaque
    // backend's JIT buffer size, result and code mapping, which ubpf_exec
    // never reads. The Rust Vm can stay shared with interpreter callbacks.
    /// # Safety
    /// Callers must serialize `compile` against other `compile`, `unload`, `register`,
    /// and JIT-execution calls, and verify bytecode before invoking the returned `Entry`.
    pub unsafe fn compile(&self) -> Option<Entry> {
        retry_jit(|size, err| unsafe {
            ubpf_set_jit_code_size(self.raw, size);
            ubpf_compile(self.raw, err)
        })
    }
}
