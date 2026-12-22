// SPDX-License-Identifier: MIT
type Helper = unsafe extern "C" fn(u64, u64, u64, u64, u64) -> u64;
use bpftime_runtime_rs::attach::{Ops, Register, Run};
extern "C" fn release(_: Addr) {}

#[allow(dead_code)]
unsafe fn register_helpers(reg: Register, ctx: Addr, [arg, ret, value]: [Helper; 3]) -> i32 {
    for (id, name, f) in [
        (183, c"bpf_get_func_arg", arg),
        (184, c"bpf_get_func_ret_id", ret),
        (186, c"bpf_get_retval", value),
    ] {
        let rc = reg(ctx, id, name.as_ptr(), f as Addr);
        if rc != 0 {
            return rc;
        }
    }
    0
}
