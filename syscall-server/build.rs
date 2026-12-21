// SPDX-License-Identifier: MIT
use std::{env, path::PathBuf, process::Command};

fn main() {
    let script = "../cmake/generate_syscall_id_table.sh";
    println!("cargo:rerun-if-changed={script}");
    println!("cargo:rerun-if-env-changed=CC");
    let table = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("syscalls");
    assert!(Command::new("bash")
        .arg(script)
        .arg(table)
        .status()
        .unwrap()
        .success());
}
