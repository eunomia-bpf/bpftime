// SPDX-License-Identifier: MIT
use bpftime_build::native::{out, run};
use std::{env, process::Command};

fn main() {
    bpftime_build::cuda::link();
    bpftime_build::output::library("bpftime-syscall-server");
    let script = "generate_syscall_id_table.sh";
    // Match the Linux targets with software sampling and iterator support.
    println!(
        "cargo:rustc-link-arg-cdylib=-Wl,--wrap=isatty\ncargo:rustc-check-cfg=cfg(linux_sampler)\ncargo:rustc-check-cfg=cfg(native_tests)\ncargo:rerun-if-env-changed=BPFTIME_TEST_RSP\ncargo:rerun-if-changed={script}\ncargo:rerun-if-env-changed=CC"
    );
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let linux = env::var("CARGO_CFG_TARGET_OS").unwrap() == "linux";
    if linux && matches!(arch.as_str(), "x86_64" | "aarch64") {
        println!("cargo:rustc-cfg=linux_sampler");
    }
    if let Ok(path) = env::var("BPFTIME_TEST_RSP") {
        println!("cargo:rerun-if-changed={path}\ncargo:rustc-cfg=native_tests\ncargo:rustc-link-arg=@{path}");
    }
    run(Command::new("bash").arg(script).arg(out().join("syscalls")));
}
