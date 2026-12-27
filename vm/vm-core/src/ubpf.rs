// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::{patch::PatchError, patch::PatchError::*, *};
use core::slice::from_raw_parts as insns;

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

impl Drop for Vm {
    fn drop(&mut self) {
        unsafe { ubpf_destroy(self.raw) };
        // The slot claim drops last, after all backend access.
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

fn create(name: Option<&CStr>) -> Option<*mut Vm> {
    (name == Some(Vm::NAME)).then_some(())?;
    let (slot, storage) = claim(&VMS)?;
    let raw = unsafe { ubpf_create() }?;
    unsafe { ubpf_set_instruction_limit(raw, 1_000_000, None) };
    // The claim grants exclusive storage and moves into the initialized VM.
    let vm = Vm {
        slot,
        raw,
        helpers: Helpers::new(),
    };
    unsafe { storage.cast::<Vm>().write(vm) };
    Some(storage.as_ptr().cast())
}

/// # Safety: If non-null, `name` must point to a valid NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn ebpf_create(name: Str) -> *mut Vm {
    create(unsafe { (!name.is_null()).then(|| CStr::from_ptr(name)) }).unwrap_or(null_mut())
}

/// # Safety: `vm` must be null or a live `ebpf_create` handle with no concurrent users.
#[no_mangle]
pub unsafe extern "C" fn ebpf_destroy(vm: *mut Vm) {
    if !vm.is_null() {
        // Move ownership out before Drop makes the slot available for reuse.
        drop(unsafe { vm.read() });
    }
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

fn load_error(no_vm: bool, no_code: bool, n: usize) -> Option<(&'static str, i32)> {
    Some(match (no_vm, no_code, n) {
        (true, _, _) => ("VM instance is null", -1),
        (_, true, _) => ("Null bytecode", -1),
        (_, _, 0) => ("Empty program", -22),
        (_, _, n) if !n.is_multiple_of(8) => ("Length of code must be a multiple of 8", -1),
        (_, _, n) if n / 8 > MAX_INSNS => ("Too many instructions (max 65535)", -1),
        _ => return None,
    })
}

/// # Safety: If non-null, `vm` is exclusively owned and `code` is readable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn ebpf_load(vm: *mut Vm, code: *const u8, len: u32, err: ErrorOut) -> i32 {
    if let Some((msg, rc)) = load_error(vm.is_null(), code.is_null(), len as usize) {
        return fail(err, Ok(msg), rc);
    }
    unsafe { (*vm).load(insns(code.cast(), len as usize / 8), err) }
}

/// # Safety: If non-null, `vm` must be valid, `out` writable, and `mem` valid for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn ebpf_exec(vm: *const Vm, mem: Ptr, len: usize, out: *mut u64) -> i32 {
    match unsafe { vm.as_ref() }.zip(NonNull::new(out)) {
        Some((vm, out)) => unsafe { ubpf_exec(vm.raw, mem, len, out) },
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn ebpf_toggle_bounds_check(vm: Option<&mut Vm>, enable: bool) -> bool {
    vm.is_some_and(|v| unsafe { ubpf_toggle_bounds_check(v.raw, enable) })
}

impl Vm {
    /// # Safety: `func` must follow the eBPF helper ABI and remain valid until VM destruction.
    pub unsafe fn register(&mut self, id: u32, name: &CStr, func: Ptr) -> i32 {
        self.helpers.register(id).map_or(-1, |(slot, target)| {
            let rc = unsafe { ubpf_register(self.raw, slot, name.as_ptr(), func) };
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

    pub fn set_data_bounds_check(&mut self, check: BoundsFn) -> i32 {
        unsafe { ubpf_register_data_bounds_check(self.raw, null_mut(), check) }
    }

    pub(super) fn load(&mut self, code: &[[u8; 8]], error: ErrorOut) -> i32 {
        // Keep the claim alive until uBPF has copied the patched instructions.
        let mut large = (code.len() > 256).then(|| claim(&LARGE));
        let buf: &mut [Insn] = match &mut large {
            None => &mut [EMPTY; 256],
            Some(Some((_, storage))) => unsafe { storage.as_mut() },
            Some(None) => return fail(error, Ok("No large program buffer available"), -1),
        };
        let Some(words) = buf.get_mut(..code.len()) else {
            return -22;
        };
        // The caller's bytecode need not be aligned for Insn; decode each 8-byte word safely.
        words
            .iter_mut()
            .zip(code)
            .for_each(|(d, &r)| *d = Insn::from_bytes(r));
        if let Err(reason) = self.helpers.patch(words) {
            return fail(error, Err(reason), -22);
        }
        let (mut err, len) = (None, size_of_val(words) as u32);
        let rc = unsafe { ubpf_load(self.raw, words.as_ptr(), len, &mut err) };
        if let (Some(out), Some(reason)) = (error, err) {
            out.write(Some(core::mem::ManuallyDrop::new(reason).0));
        }
        rc
    }

    // Compilation is serialized by the VM owner. It only writes the opaque
    // backend's JIT buffer size, result and code mapping, which ubpf_exec
    // never reads. The Rust Vm can stay shared with interpreter callbacks.
    pub fn compile(&self) -> Option<Entry> {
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
}
