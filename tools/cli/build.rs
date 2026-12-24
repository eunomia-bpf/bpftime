// SPDX-License-Identifier: MIT
use bpftime_build::native::run;
use std::env::{var, var_os};
use std::process::Command;

fn main() {
    let arch = var("CARGO_CFG_TARGET_ARCH").unwrap();
    if arch == "riscv64" {
        return;
    }
    println!("cargo:rustc-cfg=frida");
    bpftime_build::frida::link("core");
    if var("CARGO_CFG_TARGET_OS").unwrap() == "linux" {
        let path = format!("{}/bootstrap.so", var("OUT_DIR").unwrap());
        println!("cargo:rerun-if-changed=bootstrap/lib.rs");
        let target = var("TARGET").unwrap();
        let key = target.replace('-', "_").to_ascii_uppercase();
        let mut vars = vec!["RUSTC_LINKER".into(), format!("CARGO_TARGET_{key}_LINKER")];
        if target != var("HOST").unwrap() {
            vars.extend([format!("CC_{target}"), format!("CC_{key}")]);
        }
        for name in &vars {
            println!("cargo:rerun-if-env-changed={name}");
        }
        let mut rustc = Command::new(var_os("RUSTC").unwrap());
        let mut values = vars.into_iter().filter_map(|name| var(name).ok());
        if let Some(linker) = values.find(|s| !s.trim().is_empty()) {
            rustc.arg("-C").arg(format!("linker={}", linker.trim()));
        }
        rustc.args(["--edition=2021", "--crate-type=cdylib", "--target", &target]);
        run(rustc.args(["-Cpanic=abort", "-O", "bootstrap/lib.rs", "-o", &path]));
        println!("cargo:rustc-env=BPFTIME_FRIDA_BOOTSTRAP={path}");
        if arch == "x86_64" {
            println!("cargo:rustc-link-arg=-Wl,--wrap=ptrace");
        }
    }
}
