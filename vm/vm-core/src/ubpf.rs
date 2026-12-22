// SPDX-License-Identifier: MIT
use super::{free, message, patch::*, with_error, Error, ErrorOut, Jit, Ptr, Slot, Vm};
use core::ffi::{c_char, CStr};
use core::fmt::NumBuffer;
use core::mem::MaybeUninit;
use core::ptr::{self, null_mut, NonNull};

extern "C" {
    fn ubpf_create() -> Ptr;
    pub fn ubpf_destroy(vm: Ptr);
    pub fn ubpf_toggle_bounds_check(vm: Ptr, enabled: bool) -> bool;
    pub fn ubpf_set_error_print(vm: Ptr, print: super::PrintFn);
    pub fn ubpf_register_data_bounds_check(vm: Ptr, ctx: Ptr, check: super::BoundsFn) -> i32;
    pub fn ubpf_set_unwind_function_index(vm: Ptr, idx: u32) -> i32;
    pub fn ubpf_exec(vm: Ptr, mem: Ptr, len: usize, out: *mut u64) -> i32;
    pub fn ubpf_unload_code(vm: Ptr);
    pub fn ubpf_register(vm: Ptr, id: u32, name: *const c_char, func: Ptr) -> i32;
    fn ubpf_load(vm: Ptr, code: Ptr, len: u32, error: Error) -> i32;
    fn ubpf_set_instruction_limit(vm: Ptr, limit: u32, prev: *mut u32) -> i32;
    fn ubpf_set_jit_code_size(vm: Ptr, size: usize) -> i32;
    fn ubpf_compile(vm: Ptr, error: Error) -> Jit;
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
unsafe extern "C" fn silent(_: Ptr, _: *const c_char, _: ...) -> i32 {
    0
}

#[no_mangle]
pub unsafe extern "C" fn create_ubpf_vm_instance() -> Ptr {
    let vm = ubpf_create();
    if !vm.is_null() {
        ubpf_set_error_print(vm, Some(silent));
        ubpf_set_instruction_limit(vm, 1_000_000, null_mut());
    }
    vm
}

// uBPF rejects counts >= UBPF_MAX_INSTS. Keep large copies off the host stack.
const MAX_INSNS: usize = 65_535;
static LARGE: [Slot<[Insn; MAX_INSNS]>; 4] = [const { Slot::empty() }; 4];

#[forbid(unsafe_code)]
pub fn program_len(len: u32) -> Result<usize, (i32, &'static CStr)> {
    match len as usize {
        0 => Err((-22, c"Empty program")),
        n if !n.is_multiple_of(size_of::<Insn>()) => {
            Err((-1, c"Length of code must be a multiple of 8"))
        }
        n if n > MAX_INSNS * size_of::<Insn>() => Err((-1, c"Too many instructions (max 65535)")),
        n => Ok(n),
    }
}

// program_len bounds the copy into scratch or LARGE before we borrow code.
pub unsafe fn load(vm: &Vm, code: &[u8], error: ErrorOut) -> i32 {
    let bytes = code.len();
    let mut scratch = MaybeUninit::<[Insn; 256]>::uninit();
    let (buf, slot): (Ptr, _) = if bytes > size_of_val(&scratch) {
        let Some(slot) = Slot::claim(&LARGE) else {
            message(error, c"No large program buffer available");
            return -1;
        };
        (slot.storage.get().cast(), Some(slot))
    } else {
        (scratch.as_mut_ptr().cast(), None)
    };
    // The copy initializes every field of the aligned instruction prefix.
    ptr::copy_nonoverlapping(code.as_ptr(), buf.cast(), bytes);
    let words = core::slice::from_raw_parts_mut(buf.cast::<Insn>(), bytes / size_of::<Insn>());
    let rc = match vm.helpers.patch(words) {
        Ok(()) => with_error(error, |e| ubpf_load(vm.raw, buf, bytes as u32, e)),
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

pub unsafe fn compile(vm: &Vm, error: &mut *mut c_char) -> Jit {
    let mut size = 64 * 1024;
    loop {
        ubpf_set_jit_code_size(vm.raw, size);
        let jit = ubpf_compile(vm.raw, error);
        if jit.is_some() || size >= 4 * 1024 * 1024 {
            return jit;
        }
        let reason = NonNull::new(*error)?;
        if CStr::from_ptr(reason.as_ptr()) != c"Target buffer too small" {
            return None;
        }
        *error = null_mut();
        free(reason.as_ptr().cast());
        size *= 2;
    }
}
