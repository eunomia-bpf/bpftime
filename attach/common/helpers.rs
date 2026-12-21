// SPDX-License-Identifier: MIT
type Helper = unsafe extern "C" fn(u64, u64, u64, u64, u64) -> u64;
type Register = unsafe extern "C" fn(Addr, u32, Str, Helper) -> i32;

#[allow(dead_code)]
unsafe fn register_helpers(reg: Register, ctx: Addr, [arg, ret, value]: [Helper; 3]) -> i32 {
    for (id, name, f) in [
        (183, c"bpf_get_func_arg", arg),
        (184, c"bpf_get_func_ret_id", ret),
        (186, c"bpf_get_retval", value),
    ] {
        let rc = reg(ctx, id, name.as_ptr(), f);
        if rc != 0 {
            return rc;
        }
    }
    0
}
