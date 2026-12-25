// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

fn main() {
    let mut args = std::env::args_os();
    let prog = args.next().unwrap_or_else(|| "bpftimetool".into());
    let rest: Vec<_> = args.collect();
    let lvl = bpftime_standalone::bpftime_setup_cli_logging();
    std::process::exit(bpftimetool::cli::main(&prog, &rest, lvl));
}
