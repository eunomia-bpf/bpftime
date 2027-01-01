// SPDX-License-Identifier: MIT
#![deny(clippy::unwrap_used)]
#![cfg_attr(not(test), deny(clippy::expect_used))]
//! Static compiler entry for the server's optional backend module.
#![cfg(feature = "llvmbpf-compiler")]

use bpftime_runtime::elf;
use core::ffi::c_void;
use llvmbpf_compiler::{compile_aot_object, Options};

pub fn compile(code: &[u8]) -> Option<Vec<u8>> {
    #[cfg(target_arch = "x86_64")]
    let arch = 1;
    #[cfg(target_arch = "aarch64")]
    let arch = 2;
    #[cfg(target_arch = "riscv64")]
    let arch = llvmbpf_compiler::ARCH_RISCV64;
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64"
    )))]
    return None;
    let bytes = compile_aot_object(code, arch, &Options::default()).ok()?;
    let obj = elf::Object::parse(&bytes)?;
    obj.relocate(|_, _, _| Some(()))?;
    Some(bytes)
}

type Bytes = *const u8;
type Publish = unsafe extern "C" fn(*mut c_void, Bytes, usize, Bytes, usize) -> i32;

#[no_mangle]
unsafe extern "C" fn bpftime_compile_prog(code: Bytes, len: usize, ctx: *mut c_void, publish: Publish) -> i32 {
    if code.is_null() || len == 0 || len > isize::MAX as usize {
        return -22;
    }
    // Publish exactly the instruction snapshot used to produce the object.
    let bytes = core::slice::from_raw_parts(code, len).to_vec();
    let obj = compile(&bytes).unwrap_or_default();
    publish(ctx, bytes.as_ptr(), bytes.len(), obj.as_ptr(), obj.len())
}

#[test]
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64"
))]
fn reject_invalid_helper_relocation() {
    let code = [0x0000_000e_0000_0085u64, 0x95];
    let mut bytes = compile(&code.map(u64::to_le_bytes).concat()).expect("ok");
    let name = b"_bpf_helper_ext_0014";
    let pos = bytes.windows(name.len()).position(|s| s == name).expect("ok");
    bytes[pos] = b'?';
    assert!(elf::Object::parse(&bytes)
        .expect("ok")
        .relocate(|_, _, _| Some(()))
        .is_none());
}
