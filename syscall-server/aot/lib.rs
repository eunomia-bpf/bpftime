// SPDX-License-Identifier: MIT
//! Static compiler entry for the server's optional backend module.
#![cfg(feature = "llvmbpf")]

use llvmbpf::{AotObject, HelperEntry, LddwHandlers, LlvmBpfVm};
use std::ffi::c_char;

#[path = "../../vm/vm-core/src/elf.rs"]
mod elf;

// External references stay symbolic until the consuming process binds them.
extern "C" fn helper(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    0
}
extern "C" fn map_val(_: u64) -> u64 {
    0
}

fn compile(code: &[u8]) -> Option<AotObject> {
    let mut vm = LlvmBpfVm::new().ok()?;
    vm.load_code(code).ok()?;
    vm.set_lddw_handlers(LddwHandlers {
        map_val: Some(map_val),
        ..Default::default()
    })
    .ok()?;
    let mut calls = [false; 1024];
    for insn in code.as_chunks::<8>().0 {
        if insn[0] == 0x85 && insn[1] == 0 {
            let index = u32::from_le_bytes(insn[4..].try_into().ok()?);
            let seen = calls.get_mut(index as usize)?;
            if !*seen {
                vm.register_external_function(HelperEntry {
                    index,
                    name: c"helper",
                    function: helper,
                })
                .ok()?;
                *seen = true;
            }
        }
    }
    let bytes = vm.compile_aot().ok()?;
    let obj = elf::Object::parse(&bytes)?;
    obj.relocate(|_, _, _| Some(()))?;
    Some(bytes)
}

type Publish =
    unsafe extern "C" fn(i32, *const u8, usize, *const c_char, i32, *const u8, usize) -> i32;

#[no_mangle]
unsafe extern "C" fn bpftime_compile_prog(
    fd: i32,
    code: *const u8,
    n: usize,
    name: *const c_char,
    ty: i32,
    publish: Publish,
) -> i32 {
    // Publish exactly the instruction snapshot used to produce the object.
    let code = std::slice::from_raw_parts(code, n * 8).to_vec();
    let object = compile(&code).unwrap_or_default();
    publish(
        fd,
        code.as_ptr(),
        n,
        name,
        ty,
        object.as_ptr(),
        object.len(),
    )
}

#[test]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn reject_invalid_helper_relocation() {
    let code = [0x0000_000e_0000_0085u64, 0x95];
    let mut bytes = compile(&code.map(u64::to_le_bytes).concat()).unwrap();
    let name = b"_bpf_helper_ext_0014";
    let pos = bytes.windows(name.len()).position(|s| s == name).unwrap();
    bytes[pos] = b'?';
    assert!(elf::Object::parse(&bytes)
        .unwrap()
        .relocate(|_, _, _| Some(()))
        .is_none());
}
