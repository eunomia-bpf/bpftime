// SPDX-License-Identifier: MIT
use bpftime_build::native::{out, run};
use std::{env, process::Command};

fn main() {
    bpftime_build::cuda::link();
    bpftime_build::output::library("bpftime-syscall-server");
    println!("cargo:rustc-link-arg-cdylib=-Wl,--wrap=isatty");
    // Match the Linux targets with software sampling and iterator support.
    println!("cargo:rustc-check-cfg=cfg(linux_sampler)");
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let linux = env::var("CARGO_CFG_TARGET_OS").unwrap() == "linux";
    if linux && matches!(arch.as_str(), "x86_64" | "aarch64") {
        println!("cargo:rustc-cfg=linux_sampler");
    }
    println!("cargo:rustc-check-cfg=cfg(native_tests)");
    println!("cargo:rerun-if-env-changed=BPFTIME_TEST_RSP");
    if let Ok(path) = env::var("BPFTIME_TEST_RSP") {
        println!("cargo:rerun-if-changed={path}");
        println!("cargo:rustc-cfg=native_tests");
        println!("cargo:rustc-link-arg=@{path}");
    }
    let script = "generate_syscall_id_table.sh";
    println!("cargo:rerun-if-changed={script}");
    println!("cargo:rerun-if-env-changed=CC");
    run(Command::new("bash").arg(script).arg(out().join("syscalls")));
}
