// SPDX-License-Identifier: MIT
use bpftime_runtime::{ProgState, bpftime_rs_prog_aot, register_helper, rs_exec, rs_prog_unload};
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
    let mut prog: ProgState = unsafe { core::mem::zeroed() };
    prog.init_vm(&[], &mut [], Some(c"ubpf"));
    let mut out = 0;
    let ok = register_helper(&mut prog, 5, c"ktime_get_ns", noop) == 0
        && unsafe { bpftime_rs_prog_aot(&mut prog, object.as_ptr(), object.len()) } == 0
        && unsafe { rs_exec(&prog, &mut memory, &mut out, false) } == 0;
    rs_prog_unload(&mut prog, true);
    ok.then_some(out)
}

fn main() -> ExitCode {
    let Some(result) = run() else {
        return ExitCode::FAILURE;
    };
    println!("{result:x}");
    ExitCode::SUCCESS
}
