// SPDX-License-Identifier: MIT
#![cfg_attr(not(feature = "cuda"), forbid(unsafe_code))]
#![cfg_attr(feature = "cuda", allow(unsafe_code))]

fn main() {
    let mut args = std::env::args_os();
    let prog = args.next().unwrap_or_else(|| "bpftimetool".into());
    let rest: Vec<_> = args.collect();
    let lvl = bpftime_standalone::bpftime_setup_cli_logging();
    #[cfg(feature = "cuda")]
    let run = |name: &std::ffi::CStr, dims: &[i32; 7]| unsafe {
        bpftime_nv_attach_impl::bpftime_cuda_run(name.as_ptr(), dims)
    };
    let code = bpftimetool::cli::main(
        &prog,
        &rest,
        lvl,
        #[cfg(feature = "cuda")]
        run,
    );
    std::process::exit(code);
}
