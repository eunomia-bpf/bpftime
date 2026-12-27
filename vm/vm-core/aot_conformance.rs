// SPDX-License-Identifier: MIT
use bpftime_runtime::{
    bpftime_rs_prog_aot, register_helper, rs_exec, rs_prog_init, rs_prog_unload, ProgState,
};
use std::io::{self, Read};
use std::process::ExitCode;

fn bytes(input: &str) -> Option<Vec<u8>> {
    input.split_whitespace().map(|s| u8::from_str_radix(s, 16).ok()).collect()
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
        let mut p: ProgState = core::mem::zeroed();
        rs_prog_init(&mut p, c"ubpf".as_ptr());
        let mut out = 0;
        let ok = register_helper(&mut p, 5, c"ktime_get_ns".as_ptr(), noop as *mut _) == 0
            && bpftime_rs_prog_aot(&mut p, object.as_ptr(), object.len()) == 0
            && rs_exec(&p, memory.as_mut_ptr().cast(), memory.len(), &mut out, false, core::ptr::null()) == 0;
        rs_prog_unload(&mut p, true);
        ok.then_some(out)
    }
}

fn main() -> ExitCode {
    let Some(result) = run() else {
        return ExitCode::FAILURE;
    };
    println!("{result:x}");
    ExitCode::SUCCESS
}
