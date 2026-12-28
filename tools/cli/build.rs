// SPDX-License-Identifier: MIT
use bpftime_build::native::run;
use std::env::{var, var_os};
use std::process::Command;

fn main() {
    bpftime_build::cuda::link_bin("bpftime");
    let arch = var("CARGO_CFG_TARGET_ARCH").unwrap();
    if arch == "riscv64" || !bpftime_build::frida::link_bin("core", "bpftime") {
        return;
    }
    println!("cargo:rustc-cfg=frida");
    if var("CARGO_CFG_TARGET_OS").unwrap() != "linux" {
        return;
    }
    let path = format!("{}/bootstrap.so", var("OUT_DIR").unwrap());
    let tgt = var("TARGET").unwrap();
    let key = tgt.replace('-', "_").to_ascii_uppercase();
    let mut vars = vec!["RUSTC_LINKER".into(), format!("CARGO_TARGET_{key}_LINKER")];
    if tgt != var("HOST").unwrap() {
        vars.extend([format!("CC_{tgt}"), format!("CC_{key}")]);
    }
    println!("cargo:rerun-if-changed=bootstrap/lib.rs");
    let mut rustc = Command::new(var_os("RUSTC").unwrap());
    let mut linker = None;
    for env_key in &vars {
        println!("cargo:rerun-if-env-changed={env_key}");
        linker = linker.or_else(|| var(env_key).ok().filter(|val| !val.trim().is_empty()));
    }
    if let Some(linker_cmd) = linker {
        rustc.arg(format!("-Clinker={}", linker_cmd.trim()));
    }
    rustc.args(["--edition=2021", "--crate-type=cdylib", "--target", &tgt]);
    run(rustc.args(["-Cpanic=abort", "-O", "bootstrap/lib.rs", "-o", &path]));
    println!("cargo:rustc-env=BPFTIME_FRIDA_BOOTSTRAP={path}");
    if arch == "x86_64" {
        // Preserve the injected libc TCB while Frida restores exec-stop registers.
        println!("cargo:rustc-link-arg-bin=bpftime=-Wl,--wrap=ptrace\ncargo:rustc-link-arg-tests=-Wl,--wrap=ptrace");
    }
}
