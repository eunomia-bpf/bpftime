// SPDX-License-Identifier: MIT
use super::{
    free, message, patch::*, with_error, Backend, Diagnostic, Error, ErrorOut, Jit, Ptr, Slot, Vm,
};
use core::ffi::{c_char, CStr};
use core::fmt::NumBuffer;
use core::mem::MaybeUninit;
use core::ptr;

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
    pub fn ubpf_exec(vm: Backend, mem: Ptr, len: usize, out: *mut u64) -> i32;
    pub fn ubpf_unload_code(vm: Backend);
    pub fn ubpf_register(vm: Backend, id: u32, name: *const c_char, func: Ptr) -> i32;
    fn ubpf_load(vm: Backend, code: Ptr, len: u32, error: &mut Diagnostic) -> i32;
    pub fn ubpf_set_instruction_limit(vm: Backend, limit: u32, prev: Option<&mut u32>) -> i32;
    fn ubpf_set_jit_code_size(vm: Backend, size: usize) -> i32;
    fn ubpf_compile(vm: Backend, error: &mut Diagnostic) -> Jit;
}

fn diagnostic(error: PatchError, msg: &mut [u8; 96]) -> Option<&CStr> {
    #![forbid(unsafe_code)]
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
    CStr::from_bytes_until_nul(msg).ok()
}

// Never send interpreter faults to the host process's stderr by default.
pub unsafe extern "C" fn silent(_: Ptr, _: *const c_char, _: ...) -> i32 {
    0
}

// uBPF rejects counts >= UBPF_MAX_INSTS. Keep large copies off the host stack.
const MAX_INSNS: usize = 65_535;
static LARGE: [Slot<[Insn; MAX_INSNS]>; 4] = [const { Slot::empty() }; 4];

#[forbid(unsafe_code)]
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
        // Rust callers can pass instruction slices directly, bypassing the C length check.
        let bytes = size_of_val(code);
        if code.len() > MAX_INSNS || code.is_empty() {
            return -22;
        }
        let mut scratch = MaybeUninit::<[Insn; 256]>::uninit();
        let (buf, slot) = if bytes > size_of_val(&scratch) {
            let Some(slot) = Slot::claim(&LARGE) else {
                message(error, c"No large program buffer available");
                return -1;
            };
            (slot.storage.get().cast::<Insn>(), Some(slot))
        } else {
            (scratch.as_mut_ptr().cast::<Insn>(), None)
        };
        // SAFETY: Both buffers fit the selected prefix. Every Insn bit pattern is valid.
        let words = unsafe {
            ptr::copy_nonoverlapping(code.as_ptr(), buf.cast(), code.len());
            core::slice::from_raw_parts_mut(buf, code.len())
        };
        let rc = match self.helpers.patch(words) {
            Ok(()) => unsafe {
                with_error(error, |e| ubpf_load(self.raw, buf.cast(), bytes as u32, e))
            },
            Err(reason) => {
                if error.is_some() {
                    if let Some(msg) = diagnostic(reason, &mut [0; 96]) {
                        message(error, msg);
                    }
                }
                -22 // EINVAL
            }
        };
        if let Some(slot) = slot {
            slot.release();
        }
        rc
    }
}

pub unsafe fn ebpf_compile(vm: *mut Vm, error: Error) -> Jit {
    let error = error.as_mut();
    let Some(vm) = vm.as_mut() else {
        message(error, c"VM instance is null");
        return None;
    };
    with_error(error, |error| {
        let mut size = 64 * 1024;
        loop {
            ubpf_set_jit_code_size(vm.raw, size);
            let jit = ubpf_compile(vm.raw, error);
            if jit.is_some() || size >= 4 * 1024 * 1024 {
                return jit;
            }
            let reason = (*error)?;
            if CStr::from_ptr(reason.as_ptr()) != c"Target buffer too small" {
                return None;
            }
            *error = None;
            free(reason.as_ptr().cast());
            size *= 2;
        }
    })
}
