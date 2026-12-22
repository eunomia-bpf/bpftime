// SPDX-License-Identifier: MIT
use bpftime_vm::{ebpf_create, ebpf_destroy, ebpf_load_aot_object, ebpf_register};
use std::io::{self, Read};
use std::process::ExitCode;

fn bytes(input: &str) -> Option<Vec<u8>> {
    input
        .split_whitespace()
        .map(|s| u8::from_str_radix(s, 16).ok())
        .collect()
}

extern "C" fn noop(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    0
}

fn run() -> Option<u64> {
    let mut memory = bytes(&std::env::args().nth(1).unwrap_or_default())?;
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).ok()?;
    let code = bytes(&input)?;
    if code.is_empty() || !code.len().is_multiple_of(8) {
        return None;
    }
    let object = bpftime_aot::compiler::compile(&code)?;
    unsafe {
        let vm = ebpf_create(c"ubpf".as_ptr());
        if vm.is_null() {
            return None;
        }
        let result = if ebpf_register(vm, 5, c"ktime_get_ns".as_ptr(), noop as *mut _) == 0 {
            ebpf_load_aot_object(vm, object.as_ptr(), object.len())
                .map(|entry| entry(memory.as_mut_ptr().cast(), memory.len()))
        } else {
            None
        };
        ebpf_destroy(vm);
        result
    }
}

fn main() -> ExitCode {
    let Some(result) = run() else {
        return ExitCode::FAILURE;
    };
    println!("{result:x}");
    ExitCode::SUCCESS
}
