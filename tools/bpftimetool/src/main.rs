// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
fn main() {
    let args: Vec<_> = std::env::args_os().collect();
    let args: Vec<_> = args.iter().map(|arg| arg.as_os_str()).collect();
    std::process::exit(bpftimetool::cli::main(
        args[0],
        &args[1..],
        bpftime_standalone::bpftime_setup_cli_logging(),
    ));
}
