// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

fn main() {
    std::process::exit(bpftimetool::cli::main(
        #[cfg(feature = "cuda")]
        bpftime_nv_attach_impl::bpftime_cuda_run,
    ));
}
