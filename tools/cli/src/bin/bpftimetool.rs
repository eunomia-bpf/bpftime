// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

fn main() {
    let mut args = std::env::args_os();
    let prog = args.next().unwrap_or_else(|| "bpftimetool".into());
    let rest: Vec<_> = args.collect();
    let lvl = bpftime_standalone::bpftime_setup_cli_logging();
    let code = bpftimetool::cli::main(
        &prog,
        &rest,
        lvl,
        #[cfg(feature = "cuda")]
        bpftime_nv_attach_impl::bpftime_cuda_run,
    );
    std::process::exit(code);
}
