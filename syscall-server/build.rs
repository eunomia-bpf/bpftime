// SPDX-License-Identifier: MIT
use std::env;

fn main() {
    bpftime_build::link_cuda_runtime();
    bpftime_build::library("bpftime-syscall-server");
    // Match the Linux targets with software sampling and iterator support.
    println!(
        "cargo:rustc-link-arg-cdylib=-Wl,--wrap=isatty\ncargo:rustc-check-cfg=cfg(linux_sampler)\ncargo:rustc-check-cfg=cfg(native_tests)\ncargo:rerun-if-env-changed=BPFTIME_TEST_RSP"
    );
    let arch = bpftime_build::var("CARGO_CFG_TARGET_ARCH");
    let linux = bpftime_build::var("CARGO_CFG_TARGET_OS") == "linux";
    if linux && matches!(arch.as_str(), "x86_64" | "aarch64") {
        println!("cargo:rustc-cfg=linux_sampler");
    }
    if let Ok(path) = env::var("BPFTIME_TEST_RSP") {
        println!("cargo:rerun-if-changed={path}\ncargo:rustc-cfg=native_tests\ncargo:rustc-link-arg=@{path}");
    }
}
