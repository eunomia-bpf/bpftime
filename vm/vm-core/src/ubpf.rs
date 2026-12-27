// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::{patch::PatchError, patch::PatchError::*, *};
use core::{mem::ManuallyDrop, ops::Deref, ops::DerefMut, slice::from_raw_parts as insns};

// uBPF returns malloc-owned strings. Only an explicit char ** transfers ownership.
#[repr(transparent)]
struct OwnedError(NonNull<c_char>);
impl Drop for OwnedError {
    fn drop(&mut self) {
        unsafe { free(self.0.as_ptr().cast()) }
    }
}

extern "C" {
    pub(super) fn free(p: Ptr);
    fn ubpf_error(fmt: Str, ...) -> Option<NonNull<c_char>>;
    fn ubpf_create() -> Option<Backend>;
    fn ubpf_destroy(vm: Backend);
    fn ubpf_toggle_bounds_check(vm: Backend, enabled: bool) -> bool;
    fn ubpf_register_data_bounds_check(vm: Backend, ctx: Ptr, check: BoundsFn) -> i32;
    fn ubpf_set_unwind_function_index(vm: Backend, idx: u32) -> i32;
    fn ubpf_exec(vm: Backend, mem: Ptr, len: usize, out: NonNull<u64>) -> i32;
    fn ubpf_unload_code(vm: Backend);
    fn ubpf_register(vm: Backend, id: u32, name: Str, func: Ptr) -> i32;
    fn ubpf_load(vm: Backend, code: *const Insn, len: u32, error: &mut Option<OwnedError>) -> i32;
    fn ubpf_set_instruction_limit(vm: Backend, limit: u32, prev: Option<&mut u32>) -> i32;
    fn ubpf_set_jit_code_size(vm: Backend, size: usize) -> i32;
    fn ubpf_compile(vm: Backend, error: &mut Option<OwnedError>) -> Option<Entry>;
}

/// Owned slot-backed VM handle with the exact pointer layout of `*mut Vm`.
#[repr(transparent)]
pub struct VmHandle(NonNull<Vm>);

impl VmHandle {
    pub fn create(name: &CStr) -> Option<Self> {
        (name == Vm::NAME).then_some(())?;
        let (slot, storage) = claim(&VMS)?;
        let raw = unsafe { ubpf_create() }?;
        unsafe { ubpf_set_instruction_limit(raw, 1_000_000, None) };
        // The claim grants exclusive storage and moves into the initialized VM.
        let helpers = Helpers::EMPTY;
        let vm = Vm { raw, helpers, slot };
        unsafe { storage.cast::<Vm>().write(vm) };
        Some(Self(storage.cast()))
    }
}

static ERROR_LOG: AtomicPtr<()> = AtomicPtr::new(null_mut());

/// Route uBPF diagnostics into a caller-supplied log sink (e.g. runtime's shared log ring).
pub fn set_error_log(sink: fn(&[u8])) {
    ERROR_LOG.store(sink as *mut (), Release);
}

#[no_mangle]
unsafe extern "C" fn bpftime_ubpf_log(s: *const u8, n: usize) {
    if let Some(f) = NonNull::new(ERROR_LOG.load(Acquire)).filter(|_| !s.is_null() && n != 0) {
        let sink: fn(&[u8]) = unsafe { core::mem::transmute(f.as_ptr()) };
        sink(unsafe { core::slice::from_raw_parts(s, n) }.trim_ascii_end());
    }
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
        let vm = unsafe { self.0.read() };
        unsafe { ubpf_destroy(vm.raw) };
    }
}

/// # Safety: If non-null, `name` must point to a valid NUL-terminated C string.
#[no_mangle]
unsafe extern "C" fn ebpf_create(name: Str) -> *mut Vm {
    let s = (!name.is_null()).then(|| unsafe { CStr::from_ptr(name) });
    s.and_then(VmHandle::create)
        .map_or(null_mut(), |h| ManuallyDrop::new(h).0.as_ptr())
}

/// # Safety: `vm` must be null or a live `ebpf_create` handle with no concurrent users.
#[no_mangle]
unsafe extern "C" fn ebpf_destroy(vm: *mut Vm) {
    drop(NonNull::new(vm).map(VmHandle));
}

// Only an explicit char ** request requires a caller-owned, freeable copy.
fn fail(out: ErrorOut, reason: Result<&str, PatchError>, rc: i32) -> i32 {
    if let Some(out) = out {
        let (fmt, text, pc) = match reason {
            Ok(text) => (c"%.*s", text, 0),
            Err(Invalid(pc, text)) => (c"%.*s at PC %zu", text, pc),
            Err(MissingHelper(pc, id)) => {
                let fmt = c"call to nonexistent function %u at PC %zu";
                out.write(unsafe { ubpf_error(fmt.as_ptr(), id, pc) });
                return rc;
            }
        };
        // Use the backend's own malloc-owned diagnostics for load and patch errors.
        out.write(unsafe { ubpf_error(fmt.as_ptr(), text.len() as i32, text.as_ptr(), pc) });
    }
    rc
}

/// # Safety: If non-null, `vm` is exclusively owned and `code` is readable for `len` bytes.
#[no_mangle]
pub(super) unsafe extern "C" fn ebpf_load(vm: *mut Vm, p: *const u8, len: u32, e: ErrorOut) -> i32 {
    let err = match (vm.is_null(), p.is_null(), len as usize) {
        (true, _, _) => "VM instance is null",
        (_, true, _) => "Null bytecode",
        (_, _, n) if !n.is_multiple_of(8) => "Length of code must be a multiple of 8",
        _ => {
            // The caller's bytecode need not be aligned for Insn; decode each 8-byte word safely.
            let raw = unsafe { insns(p.cast(), len as usize / 8) };
            return unsafe { &mut *vm }.load(raw.iter().copied().map(Insn::from_bytes), e);
        }
    };
    fail(e, Ok(err), -1)
}

/// # Safety: If non-null, `vm` must be valid, `out` writable, and `mem` valid for `len` bytes.
#[no_mangle]
unsafe extern "C" fn ebpf_exec(vm: *const Vm, mem: Ptr, len: usize, out: *mut u64) -> i32 {
    unsafe { vm.as_ref().zip(NonNull::new(out)) }
        .map_or(-1, |(v, o)| unsafe { ubpf_exec(v.raw, mem, len, o) })
}

/// # Safety: Disabling bounds checking requires verified bytecode before execution.
#[no_mangle]
unsafe extern "C" fn ebpf_toggle_bounds_check(vm: Option<&mut Vm>, enable: bool) -> bool {
    vm.is_some_and(|v| unsafe { ubpf_toggle_bounds_check(v.raw, enable) })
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
            let rc = unsafe { ubpf_register(self.raw, slot, name.as_ptr(), func as Ptr) };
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
        unsafe { ubpf_register_data_bounds_check(self.raw, null_mut(), check) }
    }

    /// Execute loaded bytecode on the bounds-checked interpreter.
    pub fn exec(&self, mem: &mut [u8]) -> Result<u64, i32> {
        let mut out = 0;
        let ptr = [null_mut(), mem.as_mut_ptr().cast()][usize::from(!mem.is_empty())];
        let rc = unsafe { ubpf_exec(self.raw, ptr, mem.len(), NonNull::from(&mut out)) };
        (rc == 0).then_some(out).ok_or(rc)
    }

    pub(super) fn load<I: ExactSizeIterator<Item = Insn>>(&mut self, code: I, e: ErrorOut) -> i32 {
        match code.len() {
            0 => return fail(e, Ok("Empty program"), -22),
            n if n > MAX_INSNS => return fail(e, Ok("Too many instructions (max 65535)"), -1),
            _ => {}
        }
        // Keep the claim alive until uBPF has copied the patched instructions.
        let mut large = (code.len() > 256).then(|| claim(&LARGE));
        let buf: &mut [Insn] = match &mut large {
            None => &mut [EMPTY; 256],
            Some(Some((_, storage))) => unsafe { storage.as_mut() },
            Some(None) => return fail(e, Ok("No large program buffer available"), -1),
        };
        let Some(words) = buf.get_mut(..code.len()) else {
            return -22;
        };
        words.iter_mut().zip(code).for_each(|(d, s)| *d = s);
        if let Err(reason) = self.helpers.patch(words) {
            return fail(e, Err(reason), -22);
        }
        let (mut err, bytes) = (None, size_of_val(words) as u32);
        let rc = unsafe { ubpf_load(self.raw, words.as_ptr(), bytes, &mut err) };
        if let (Some(out), Some(reason)) = (e, err) {
            out.write(Some(ManuallyDrop::new(reason).0));
        }
        rc
    }

    pub fn load_insns(&mut self, code: &[Insn]) -> i32 {
        self.load(code.iter().copied(), None)
    }

    fn compile_jit(&self) -> Option<Entry> {
        // Retry only the buffer-size diagnostic, from 64 KiB through 4 MiB.
        for shift in 16..=22 {
            let mut err = None;
            unsafe { ubpf_set_jit_code_size(self.raw, 1 << shift) };
            let jit = unsafe { ubpf_compile(self.raw, &mut err) };
            if jit.is_some() || shift == 22 {
                return jit;
            }
            (unsafe { CStr::from_ptr(err?.0.as_ptr()) } == c"Target buffer too small")
                .then_some(())?;
        }
        None
    }

    // Compilation is serialized by the VM owner. It only writes the opaque
    // backend's JIT buffer size, result and code mapping, which ubpf_exec
    // never reads. The Rust Vm can stay shared with interpreter callbacks.
    /// # Safety
    /// Callers must serialize `compile` against other `compile`, `unload`, `register`,
    /// and JIT-execution calls, and verify bytecode before invoking the returned `Entry`.
    pub unsafe fn compile(&self) -> Option<Entry> {
        self.compile_jit()
    }
}
