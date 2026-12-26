// SPDX-License-Identifier: MIT
use bpftime_build::native::run;
use std::env::{var, var_os};
use std::process::Command;

fn main() {
    // Keep CUDA/frida-gum linking isolated to bpftimetool so bpftime never clashes with frida-core.
    bpftime_build::cuda::link_bin("bpftimetool");
    let arch = var("CARGO_CFG_TARGET_ARCH").unwrap();
    if arch == "riscv64" {
        return;
    }
    println!("cargo:rustc-cfg=frida");
    bpftime_build::frida::link_bin("core", "bpftime");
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
    for k in &vars {
        println!("cargo:rerun-if-env-changed={k}");
        linker = linker.or_else(|| var(k).ok().filter(|v| !v.trim().is_empty()));
    }
    if let Some(l) = linker {
        rustc.arg(format!("-Clinker={}", l.trim()));
    }
    rustc.args(["--edition=2021", "--crate-type=cdylib", "--target", &tgt]);
    run(rustc.args(["-Cpanic=abort", "-O", "bootstrap/lib.rs", "-o", &path]));
    let raw = std::fs::read(&path).unwrap();
    for s in [b"\0dprintf\0".as_slice(), b"\0printf\0", b"\0fprintf\0", b"\0puts\0", b"\0fputs\0", b"\0fwrite\0", b"\0putchar\0", b"\0write\0", b"\0writev\0", b"\0dlerror\0"] {
        assert!(!raw.windows(s.len()).any(|w| w == s), "bootstrap.so must not import {s:?}");
    }
    println!("cargo:rustc-env=BPFTIME_FRIDA_BOOTSTRAP={path}");
    if arch == "x86_64" {
        // Preserve the injected libc TCB while Frida restores exec-stop registers.
        println!("cargo:rustc-link-arg-bin=bpftime=-Wl,--wrap=ptrace");
        println!("cargo:rustc-link-arg-tests=-Wl,--wrap=ptrace");
    }
}
