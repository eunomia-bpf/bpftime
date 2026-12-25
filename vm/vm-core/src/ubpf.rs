// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::{patch::PatchError, patch::PatchError::*, *};
use bpftime_attach_common::{return_if, some_or_return};
use core::slice::from_raw_parts as insns;

// uBPF returns malloc-owned strings. Only an explicit char ** transfers ownership.
#[repr(transparent)]
struct OwnedError(NonNull<c_char>);

impl Drop for OwnedError {
    fn drop(&mut self) {
        unsafe { free(self.0.as_ptr().cast()) }
    }
}

type ErrorPrint = unsafe extern "C" fn(Ptr, Str, ...) -> i32;

extern "C" {
    pub(super) fn free(p: Ptr);
    fn ubpf_error(fmt: Str, ...) -> Diagnostic;
    fn ubpf_create() -> Option<Backend>;
    fn ubpf_destroy(vm: Backend);
    fn ubpf_toggle_bounds_check(vm: Backend, enabled: bool) -> bool;
    fn ubpf_set_error_print(vm: Backend, print: ErrorPrint);
    fn ubpf_register_data_bounds_check(vm: Backend, ctx: Ptr, check: BoundsFn) -> i32;
    fn ubpf_set_unwind_function_index(vm: Backend, idx: u32) -> i32;
    fn ubpf_exec(vm: Backend, mem: Ptr, len: usize, out: NonNull<u64>) -> i32;
    fn ubpf_unload_code(vm: Backend);
    fn ubpf_register(vm: Backend, id: u32, name: Str, func: Ptr) -> i32;
    fn ubpf_load(vm: Backend, code: *const Insn, len: u32, error: &mut Option<OwnedError>) -> i32;
    fn ubpf_set_instruction_limit(vm: Backend, limit: u32, prev: Option<&mut u32>) -> i32;
    fn ubpf_set_jit_code_size(vm: Backend, size: usize) -> i32;
    fn ubpf_compile(vm: Backend, error: &mut Option<OwnedError>) -> Jit;
}

// Never send interpreter faults to the host process's stderr by default.
unsafe extern "C" fn silent(_: Ptr, _: Str, _: ...) -> i32 {
    0
}

impl Drop for Vm {
    fn drop(&mut self) {
        self.image = None;
        unsafe { ubpf_destroy(self.raw) };
        // The slot claim drops last, after all backend access.
    }
}

fn create(name: Option<&CStr>) -> *mut Vm {
    return_if!(name != Some(Vm::NAME), null_mut());
    let (slot, storage) = some_or_return!(claim(&VMS), null_mut());
    let raw = some_or_return!(unsafe { ubpf_create() }, null_mut());
    unsafe { ubpf_set_error_print(raw, silent) };
    unsafe { ubpf_set_instruction_limit(raw, 1_000_000, None) };
    // The claim grants exclusive storage and moves into the initialized VM.
    let vm = Vm {
        slot,
        raw,
        helpers: Helpers::new(),
        image: None,
    };
    unsafe { storage.cast::<Vm>().write(vm) };
    storage.as_ptr().cast()
}

/// # Safety: If non-null, `name` must point to a valid NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn ebpf_create(name: Str) -> *mut Vm {
    create(unsafe { (!name.is_null()).then(|| CStr::from_ptr(name)) })
}

/// # Safety: `vm` must be null or a live `ebpf_create` handle with no concurrent users.
#[no_mangle]
pub unsafe extern "C" fn ebpf_destroy(vm: *mut Vm) {
    return_if!(vm.is_null());
    // Move ownership out before Drop makes the slot available for reuse.
    drop(unsafe { vm.read() });
}

// Only an explicit char ** request requires a caller-owned, freeable copy.
fn fail(out: ErrorOut, reason: Result<&str, PatchError>, rc: i32) -> i32 {
    let out = some_or_return!(out, rc);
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
    rc
}

fn load_checked<'a>(
    vm: Option<&mut Vm>,
    code_null: bool,
    len: u32,
    err: ErrorOut,
    code: impl FnOnce(usize) -> &'a [[u8; 8]],
) -> i32 {
    let msg = match (vm, code_null, len as usize) {
        (None, _, _) => "VM instance is null",
        (_, true, _) => "Null bytecode",
        (_, _, 0) => return fail(err, Ok("Empty program"), -22),
        (_, _, count) if !count.is_multiple_of(8) => "Length of code must be a multiple of 8",
        (_, _, count) if count / 8 > MAX_INSNS => "Too many instructions (max 65535)",
        (Some(vm), _, count) => return vm.load(code(count / 8), err),
    };
    fail(err, Ok(msg), -1)
}

/// # Safety: If non-null, `vm` is exclusively owned and `code` is readable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn ebpf_load(vm: *mut Vm, code: *const u8, len: u32, err: ErrorOut) -> i32 {
    let slice = |count| unsafe { insns(code.cast(), count) };
    load_checked(unsafe { vm.as_mut() }, code.is_null(), len, err, slice)
}

/// # Safety: If non-null, `vm` must be valid, `out` writable, and `mem` valid for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn ebpf_exec(vm: *const Vm, mem: Ptr, len: usize, out: *mut u64) -> i32 {
    let (vm, out) = some_or_return!(unsafe { vm.as_ref() }.zip(NonNull::new(out)), -1);
    let aot = |entry: aot::Entry| unsafe { out.write(entry(mem, len)) };
    vm.dispatch(aot, |raw| unsafe { ubpf_exec(raw, mem, len, out) })
}

#[no_mangle]
pub extern "C" fn ebpf_toggle_bounds_check(vm: Option<&mut Vm>, enable: bool) -> bool {
    vm.is_some_and(|v| unsafe { ubpf_toggle_bounds_check(v.raw, enable) })
}

fn add(vm: &mut Vm, id: u32, tail: bool, ptr: usize, reg: impl FnOnce(Backend, u32) -> i32) -> i32 {
    let (slot, target) = some_or_return!(vm.helpers.register(id), -1);
    let rc = reg(vm.raw, slot);
    return_if!(rc != 0, rc);
    *target = ptr;
    return_if!(!tail, 0);
    unsafe { ubpf_set_unwind_function_index(vm.raw, slot) }
}

impl Vm {
    fn dispatch(&self, aot: impl FnOnce(aot::Entry), interp: impl FnOnce(Backend) -> i32) -> i32 {
        match &self.image {
            Some((_, entry)) => (aot(*entry), 0).1,
            None => interp(self.raw),
        }
    }

    /// # Safety: `func` must follow the eBPF helper ABI and remain valid until VM destruction.
    pub unsafe fn register(&mut self, id: u32, name: &CStr, func: Ptr) -> i32 {
        let reg = |raw, slot| unsafe { ubpf_register(raw, slot, name.as_ptr(), func) };
        add(self, id, name == c"bpf_tail_call", func as usize, reg)
    }

    pub fn unload(&mut self) {
        self.image = None;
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
        let words = some_or_return!(buf.get_mut(..code.len()), -22);
        // The caller's bytecode need not be aligned for Insn; decode each 8-byte word safely.
        for (dst, &raw) in words.iter_mut().zip(code) {
            *dst = Insn::from_bytes(raw);
        }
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
    pub fn compile(&self) -> Jit {
        // Retry only the buffer-size diagnostic, from 64 KiB through 4 MiB.
        for shift in 16..=22 {
            let mut err = None;
            unsafe { ubpf_set_jit_code_size(self.raw, 1 << shift) };
            let jit = unsafe { ubpf_compile(self.raw, &mut err) };
            return_if!(jit.is_some() || shift == 22, jit);
            check(unsafe { CStr::from_ptr(err?.0.as_ptr()) } == c"Target buffer too small")?;
        }
        None
    }
}
