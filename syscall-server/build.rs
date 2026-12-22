// SPDX-License-Identifier: MIT
#[path = "../tools/build/cuda.rs"]
mod cuda;
#[path = "../tools/build/output.rs"]
mod output;
use std::{env, path::PathBuf, process::Command};

fn main() {
    cuda::link();
    output::library("bpftime-syscall-server");
    println!("cargo:rustc-link-arg-cdylib=-Wl,--wrap=isatty");
    println!("cargo:rustc-check-cfg=cfg(native_tests)");
    println!("cargo:rerun-if-env-changed=BPFTIME_TEST_RSP");
    if let Ok(path) = env::var("BPFTIME_TEST_RSP") {
        println!("cargo:rerun-if-changed={path}");
        println!("cargo:rustc-cfg=native_tests");
        println!("cargo:rustc-link-arg=@{path}");
    }
    println!("cargo:rerun-if-env-changed=DEFAULT_LOGGER_OUTPUT_PATH");
    println!(
        "cargo:rustc-env=DEFAULT_LOGGER_OUTPUT_PATH={}",
        env::var("DEFAULT_LOGGER_OUTPUT_PATH").unwrap_or_default()
    );
    let script = "generate_syscall_id_table.sh";
    println!("cargo:rerun-if-changed={script}");
    println!("cargo:rerun-if-env-changed=CC");
    let table = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("syscalls");
    assert!(Command::new("bash")
        .arg(script)
        .arg(&table)
        .status()
        .unwrap()
        .success());
}
