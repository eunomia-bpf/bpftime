// SPDX-License-Identifier: MIT
use super::{free, message, patch::*, with_error, Error, Jit, Ptr, Slot};
use core::ffi::{c_char, CStr};
use core::mem::MaybeUninit;
use core::ptr::{self, null_mut, NonNull};

extern "C" {
    fn ubpf_create() -> Ptr;
    pub fn ubpf_destroy(vm: Ptr);
    pub fn ubpf_toggle_bounds_check(vm: Ptr, enabled: bool) -> bool;
    pub fn ubpf_set_error_print(vm: Ptr, print: super::PrintFn);
    pub fn ubpf_register_data_bounds_check(vm: Ptr, ctx: Ptr, check: super::BoundsFn) -> i32;
    pub fn ubpf_set_unwind_function_index(vm: Ptr, idx: u32) -> i32;
    pub fn ubpf_set_pointer_secret(vm: Ptr, secret: u64) -> i32;
    pub fn ubpf_exec(vm: Ptr, mem: Ptr, len: usize, out: *mut u64) -> i32;
    pub fn ubpf_unload_code(vm: Ptr);
    fn ubpf_register(vm: Ptr, id: u32, name: *const c_char, func: Ptr) -> i32;
    fn ubpf_load(vm: Ptr, code: Ptr, len: u32, error: Error) -> i32;
    fn ubpf_set_instruction_limit(vm: Ptr, limit: u32, prev: *mut u32) -> i32;
    fn ubpf_set_jit_code_size(vm: Ptr, size: usize) -> i32;
    fn ubpf_compile(vm: Ptr, error: Error) -> Jit;
}

fn decimal(mut value: usize) -> impl Iterator<Item = u8> {
    let mut digits = [0; 20];
    let mut len = 0;
    for digit in &mut digits {
        *digit = b'0' + (value % 10) as u8;
        len += 1;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    digits.into_iter().take(len).rev()
}

fn diagnostic(error: PatchError) -> [u8; 96] {
    #![forbid(unsafe_code)]
    let (pc, reason, id) = match error {
        PatchError::Invalid(pc, reason) => (pc, reason, None),
        PatchError::MissingHelper(pc, id) => {
            (pc, "call to nonexistent function ", Some(id as usize))
        }
    };
    let text = reason
        .bytes()
        .chain(id.into_iter().flat_map(decimal))
        .chain(" at PC ".bytes())
        .chain(decimal(pc));
    let mut msg = [0; 96];
    for (dst, byte) in msg.iter_mut().take(95).zip(text) {
        *dst = byte;
    }
    msg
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

pub unsafe fn register(
    vm: Ptr,
    helpers: &mut Helpers,
    id: u32,
    name: *const c_char,
    func: Ptr,
) -> i32 {
    let Some(slot) = helpers.register(id) else {
        return -1;
    };
    let rc = ubpf_register(vm, slot, name, func);
    if rc == 0 {
        if let Some(p) = helpers.targets.get_mut(slot.wrapping_sub(1) as usize) {
            *p = func as usize;
        }
    }
    if rc == 0 && CStr::from_ptr(name) == c"bpf_tail_call" {
        ubpf_set_unwind_function_index(vm, slot)
    } else {
        rc
    }
}

// uBPF rejects counts >= UBPF_MAX_INSTS. Keep large copies off the host stack.
const MAX_INSNS: usize = 65_535;
static LARGE: [Slot<[Insn; MAX_INSNS]>; 4] = [const { Slot::empty() }; 4];

pub unsafe fn load(vm: Ptr, helpers: &Helpers, code: *const u8, len: u32, error: Error) -> i32 {
    if len == 0 {
        message(error, c"Empty program");
        return -22;
    }
    if !len.is_multiple_of(8) {
        message(error, c"Length of code must be a multiple of 8");
        return -1;
    }
    // uBPF copies the patched program. Never mutate the caller's bytecode.
    let bytes = len as usize;
    let mut scratch = MaybeUninit::<[Insn; 256]>::uninit();
    if bytes > MAX_INSNS * size_of::<Insn>() {
        message(error, c"Too many instructions (max 65535)");
        return -1;
    }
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
    ptr::copy_nonoverlapping(code, buf.cast(), bytes);
    let words = core::slice::from_raw_parts_mut(buf.cast::<Insn>(), bytes / 8);
    let rc = match helpers.patch(words) {
        Ok(()) => with_error(error, |e| ubpf_load(vm, buf, len, e)),
        Err(reason) => {
            if !error.is_null() {
                let msg = diagnostic(reason);
                message(error, CStr::from_ptr(msg.as_ptr().cast()));
            }
            -22 // EINVAL
        }
    };
    if let Some(slot) = slot {
        slot.release();
    }
    rc
}

pub unsafe fn compile(vm: Ptr, error: &mut *mut c_char) -> Jit {
    let mut size = 64 * 1024;
    loop {
        ubpf_set_jit_code_size(vm, size);
        let jit = ubpf_compile(vm, error);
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
