// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::{free, message, patch::*, Backend, ErrorOut, Jit, Ptr, Slot, Vm};
use core::ffi::{c_char, CStr};
use core::fmt::NumBuffer;
use core::ptr::NonNull;

// uBPF returns malloc-owned strings. Only an explicit char ** transfers ownership.
#[repr(transparent)]
struct OwnedError(NonNull<c_char>);

impl Drop for OwnedError {
    fn drop(&mut self) {
        unsafe { free(self.0.as_ptr().cast()) }
    }
}

extern "C" {
    pub fn ubpf_create() -> Option<Backend>;
    pub fn ubpf_destroy(vm: Backend);
    pub fn ubpf_toggle_bounds_check(vm: Backend, enabled: bool) -> bool;
    pub fn ubpf_set_error_print(
        vm: Backend,
        print: unsafe extern "C" fn(Ptr, *const c_char, ...) -> i32,
    );
    pub fn ubpf_register_data_bounds_check(vm: Backend, ctx: Ptr, check: super::BoundsFn) -> i32;
    pub fn ubpf_set_unwind_function_index(vm: Backend, idx: u32) -> i32;
    pub fn ubpf_exec(vm: Backend, mem: Ptr, len: usize, out: NonNull<u64>) -> i32;
    pub fn ubpf_unload_code(vm: Backend);
    pub fn ubpf_register(vm: Backend, id: u32, name: NonNull<c_char>, func: Ptr) -> i32;
    fn ubpf_load(vm: Backend, code: NonNull<Insn>, len: u32, error: &mut Option<OwnedError>)
        -> i32;
    pub fn ubpf_set_instruction_limit(vm: Backend, limit: u32, prev: Option<&mut u32>) -> i32;
    fn ubpf_set_jit_code_size(vm: Backend, size: usize) -> i32;
    fn ubpf_compile(vm: Backend, error: &mut Option<OwnedError>) -> Jit;
}

fn diagnostic(error: PatchError, out: ErrorOut) {
    let Some(out) = out else { return };
    let mut msg = [0; 96];
    let mut id_buf = NumBuffer::new();
    let (pc, reason, id) = match error {
        PatchError::Invalid(pc, reason) => (pc, reason, ""),
        PatchError::MissingHelper(pc, id) => (
            pc,
            "call to nonexistent function ",
            id.format_into(&mut id_buf),
        ),
    };
    let mut pc_buf = NumBuffer::new();
    let text = [reason, id, " at PC ", pc.format_into(&mut pc_buf)];
    let bytes = text.into_iter().flat_map(str::bytes);
    for (dst, byte) in msg.iter_mut().take(95).zip(bytes) {
        *dst = byte;
    }
    if let Ok(reason) = CStr::from_bytes_until_nul(&msg) {
        message(Some(out), reason);
    }
}

// Never send interpreter faults to the host process's stderr by default.
pub unsafe extern "C" fn silent(_: Ptr, _: *const c_char, _: ...) -> i32 {
    0
}

// uBPF rejects counts >= UBPF_MAX_INSTS. Keep large copies off the host stack.
const MAX_INSNS: usize = 65_535;
const EMPTY: Insn = Insn::decode([0; 8]);
static LARGE: [Slot<[Insn; MAX_INSNS]>; 4] = [const { Slot::new([EMPTY; MAX_INSNS]) }; 4];

pub fn instruction_count(len: u32) -> Result<usize, (i32, &'static CStr)> {
    match len as usize {
        0 => Err((-22, c"Empty program")),
        n if !n.is_multiple_of(size_of::<Insn>()) => {
            Err((-1, c"Length of code must be a multiple of 8"))
        }
        n if n > MAX_INSNS * size_of::<Insn>() => Err((-1, c"Too many instructions (max 65535)")),
        n => Ok(n / size_of::<Insn>()),
    }
}

impl Vm {
    pub(super) fn load(&mut self, code: &[[u8; 8]], error: ErrorOut) -> i32 {
        if code.len() <= 256 {
            return self.load_into(code, &mut [EMPTY; 256], error);
        }
        let Some(slot) = Slot::claim(&LARGE) else {
            message(error, c"No large program buffer available");
            return -1;
        };
        // The claim keeps the buffer exclusive through the load.
        self.load_into(code, unsafe { &mut *slot.0.storage.get() }, error)
    }

    fn load_into(&mut self, code: &[[u8; 8]], buf: &mut [Insn], error: ErrorOut) -> i32 {
        let Some(words) = buf.get_mut(..code.len()).filter(|s| !s.is_empty()) else {
            return -22;
        };
        for (word, &bytes) in words.iter_mut().zip(code) {
            *word = Insn::decode(bytes);
        }
        if let Err(reason) = self.helpers.patch(words) {
            diagnostic(reason, error);
            return -22;
        }
        let mut err = None;
        let len = size_of_val(words) as u32;
        let rc = unsafe { ubpf_load(self.raw, NonNull::from(words).cast(), len, &mut err) };
        if let (Some(out), Some(reason)) = (error, err) {
            out.write(Some(core::mem::ManuallyDrop::new(reason).0));
        }
        rc
    }

    // Compilation is serialized by the VM owner. It only writes the opaque
    // backend's JIT buffer size, result and code mapping, which ubpf_exec
    // never reads. The Rust Vm can stay shared with interpreter callbacks.
    pub fn compile(&self) -> Jit {
        let mut size = 64 * 1024;
        loop {
            let mut err = None;
            let jit = unsafe {
                ubpf_set_jit_code_size(self.raw, size);
                ubpf_compile(self.raw, &mut err)
            };
            if jit.is_some() || size >= 4 * 1024 * 1024 {
                return jit;
            }
            let reason = err?;
            if unsafe { CStr::from_ptr(reason.0.as_ptr()) } != c"Target buffer too small" {
                return None;
            }
            size *= 2;
        }
    }
}
