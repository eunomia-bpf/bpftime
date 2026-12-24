// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::{patch::PatchError::*, *};
use core::slice::from_raw_parts;

// uBPF returns malloc-owned strings. Only an explicit char ** transfers ownership.
#[repr(transparent)]
struct OwnedError(NonNull<c_char>);

impl Drop for OwnedError {
    fn drop(&mut self) {
        unsafe { free(self.0.as_ptr().cast()) }
    }
}

type ErrorPrint = unsafe extern "C" fn(Ptr, *const c_char, ...) -> i32;

extern "C" {
    pub(super) fn free(p: Ptr);
    fn strdup(s: *const c_char) -> Diagnostic;
    fn ubpf_error(fmt: *const c_char, ...) -> Diagnostic;
    fn ubpf_create() -> Option<Backend>;
    fn ubpf_destroy(vm: Backend);
    fn ubpf_toggle_bounds_check(vm: Backend, enabled: bool) -> bool;
    fn ubpf_set_error_print(vm: Backend, print: ErrorPrint);
    fn ubpf_register_data_bounds_check(vm: Backend, ctx: Ptr, check: BoundsFn) -> i32;
    fn ubpf_set_unwind_function_index(vm: Backend, idx: u32) -> i32;
    fn ubpf_exec(vm: Backend, mem: Ptr, len: usize, out: NonNull<u64>) -> i32;
    fn ubpf_unload_code(vm: Backend);
    fn ubpf_register(vm: Backend, id: u32, name: *const c_char, func: Ptr) -> i32;
    fn ubpf_load(vm: Backend, code: *const Insn, len: u32, error: &mut Option<OwnedError>) -> i32;
    fn ubpf_set_instruction_limit(vm: Backend, limit: u32, prev: Option<&mut u32>) -> i32;
    fn ubpf_set_jit_code_size(vm: Backend, size: usize) -> i32;
    fn ubpf_compile(vm: Backend, error: &mut Option<OwnedError>) -> Jit;
}

// Never send interpreter faults to the host process's stderr by default.
unsafe extern "C" fn silent(_: Ptr, _: *const c_char, _: ...) -> i32 {
    0
}

impl Drop for Vm {
    fn drop(&mut self) {
        self.image = None;
        unsafe { ubpf_destroy(self.raw) };
        // The slot claim drops last, after all backend access.
    }
}

#[no_mangle]
pub unsafe extern "C" fn ebpf_create(name: *const c_char) -> *mut Vm {
    let create = || {
        check(!name.is_null() && unsafe { CStr::from_ptr(name) } == Vm::NAME)?;
        let (slot, storage) = claim(&VMS)?;
        let raw = unsafe { ubpf_create() }?;
        unsafe { ubpf_set_error_print(raw, silent) };
        unsafe { ubpf_set_instruction_limit(raw, 1_000_000, None) };

        // The claim grants exclusive storage and moves into the initialized VM.
        let vm = Vm {
            slot,
            raw,
            helpers: Helpers::new(),
            image: None,
        };
        Some(unsafe { (*storage).write(vm) } as *mut Vm)
    };
    create().unwrap_or(null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn ebpf_destroy(vm: *mut Vm) {
    if !vm.is_null() {
        // Move ownership out before Drop makes the slot available for reuse.
        drop(unsafe { vm.read() });
    }
}

// Only an explicit char ** request requires a caller-owned, freeable copy.
fn fail(out: ErrorOut, reason: &CStr, rc: i32) -> i32 {
    if let Some(out) = out {
        out.write(unsafe { strdup(reason.as_ptr()) });
    }
    rc
}

#[no_mangle]
pub unsafe extern "C" fn ebpf_load(vm: *mut Vm, code: *const u8, len: u32, error: ErrorOut) -> i32 {
    match (unsafe { vm.as_mut() }, len as usize) {
        (None, _) => fail(error, c"VM instance is null", -1),
        _ if code.is_null() => fail(error, c"Null bytecode", -1),
        (_, 0) => fail(error, c"Empty program", -22),
        (_, n) if !n.is_multiple_of(8) => {
            fail(error, c"Length of code must be a multiple of 8", -1)
        }
        (_, n) if n / 8 > MAX_INSNS => fail(error, c"Too many instructions (max 65535)", -1),
        (Some(v), n) => v.load(unsafe { from_raw_parts(code.cast(), n / 8) }, error),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ebpf_exec(vm: *const Vm, mem: Ptr, len: usize, out: *mut u64) -> i32 {
    let (Some(v), Some(out)) = (unsafe { vm.as_ref() }, NonNull::new(out)) else {
        return -1;
    };
    if let Some((_, entry)) = &v.image {
        unsafe { out.write(entry(mem, len)) };
        return 0;
    }
    unsafe { ubpf_exec(v.raw, mem, len, out) }
}

#[no_mangle]
pub extern "C" fn ebpf_toggle_bounds_check(vm: Option<&mut Vm>, enable: bool) -> bool {
    vm.is_some_and(|v| unsafe { ubpf_toggle_bounds_check(v.raw, enable) })
}

impl Vm {
    /// The backend retains the helper name and function until destruction.
    pub unsafe fn register(&mut self, id: u32, name: &CStr, func: Ptr) -> i32 {
        let Some((slot, target)) = self.helpers.register(id) else {
            return -1;
        };
        let rc = unsafe { ubpf_register(self.raw, slot, name.as_ptr(), func) };
        if rc == 0 {
            *target = func as usize;
            if name == c"bpf_tail_call" {
                return unsafe { ubpf_set_unwind_function_index(self.raw, slot) };
            }
        }
        rc
    }

    pub fn unload(&mut self) {
        self.image = None;
        unsafe { ubpf_unload_code(self.raw) }
    }

    pub fn set_data_bounds_check(&mut self, check: BoundsFn) -> i32 {
        unsafe { ubpf_register_data_bounds_check(self.raw, null_mut(), check) }
    }

    pub(super) fn load(&mut self, code: &[[u8; 8]], error: ErrorOut) -> i32 {
        if code.len() <= 256 {
            return self.load_into(code, &mut [EMPTY; 256], error);
        }
        let Some((_claim, storage)) = claim(&LARGE) else {
            return fail(error, c"No large program buffer available", -1);
        };
        // The claim keeps the buffer exclusive through the load.
        self.load_into(code, unsafe { &mut *storage }, error)
    }

    fn load_into(&mut self, code: &[[u8; 8]], buf: &mut [Insn], error: ErrorOut) -> i32 {
        let Some(words) = buf.get_mut(..code.len()).filter(|s| !s.is_empty()) else {
            return -22;
        };

        // The caller's bytecode need not be aligned for Insn. Its eight bytes
        // are exactly the native instruction layout and all bit patterns are valid.
        unsafe { copy_nonoverlapping(code.as_ptr(), words.as_mut_ptr().cast(), code.len()) };
        if let Err(reason) = self.helpers.patch(words) {
            // Use the backend's own malloc-owned diagnostics for patch errors.
            if let Some(out) = error {
                let missing = c"call to nonexistent function %u at PC %zu";
                out.write(match reason {
                    Invalid(pc, text) => {
                        let len = text.len() as i32;
                        unsafe { ubpf_error(c"%.*s at PC %zu".as_ptr(), len, text.as_ptr(), pc) }
                    }
                    MissingHelper(pc, id) => unsafe { ubpf_error(missing.as_ptr(), id, pc) },
                });
            }
            return -22;
        }

        let mut err = None;
        let len = size_of_val(words) as u32;
        let rc = unsafe { ubpf_load(self.raw, words.as_ptr(), len, &mut err) };
        if let (Some(out), Some(reason)) = (error, err) {
            out.write(Some(core::mem::ManuallyDrop::new(reason).0));
        }
        rc
    }

    // Compilation is serialized by the VM owner. It only writes the opaque
    // backend's JIT buffer size, result and code mapping, which ubpf_exec
    // never reads. The Rust Vm can stay shared with interpreter callbacks.
    pub fn compile(&self) -> Jit {
        // Retry only the buffer-size diagnostic, from 64 KiB through 4 MiB.
        for shift in 16..=22 {
            let mut err = None;
            unsafe { ubpf_set_jit_code_size(self.raw, 1 << shift) };
            let jit = unsafe { ubpf_compile(self.raw, &mut err) };
            if jit.is_some() || shift == 22 {
                return jit;
            }
            let reason = err?;
            check(unsafe { CStr::from_ptr(reason.0.as_ptr()) } == c"Target buffer too small")?;
        }
        None
    }
}
