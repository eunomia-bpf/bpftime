// SPDX-License-Identifier: MIT
pub type Helper = unsafe extern "C" fn(u64, u64, u64, u64, u64) -> u64;
use bpftime_attach_common::Addr;
use bpftime_runtime::Register;
pub extern "C" fn release(_: Addr) {}

/// # Safety
/// The registration callback must accept the supplied context and helper addresses.
#[allow(unsafe_code)]
pub unsafe fn register_helpers(reg: Register, ctx: Addr, [arg, ret, value]: [Helper; 3]) -> i32 {
    for (id, name, f) in [
        (183, c"bpf_get_func_arg", arg),
        (184, c"bpf_get_func_ret_id", ret),
        (186, c"bpf_get_retval", value),
    ] {
        let rc = unsafe { reg(ctx, id, name.as_ptr(), f as Addr) };
        bpftime_runtime::return_if!(rc != 0, rc);
    }
    0
}
