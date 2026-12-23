// SPDX-License-Identifier: MIT
use std::{env, process::Command};
fn main() {
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    if arch == "riscv64" {
        return;
    }
    println!("cargo:rustc-cfg=frida");
    bpftime_build::frida::link("core");
    if env::var("CARGO_CFG_TARGET_OS").unwrap() == "linux" {
        let path = format!("{}/bootstrap.so", env::var("OUT_DIR").unwrap());
        println!("cargo:rerun-if-changed=bootstrap/lib.rs");
        let target = env::var("TARGET").unwrap();
        let key = target.replace('-', "_").to_ascii_uppercase();
        let mut vars = vec![
            String::from("RUSTC_LINKER"),
            format!("CARGO_TARGET_{key}_LINKER"),
        ];
        if target != env::var("HOST").unwrap() {
            vars.push(format!("CC_{target}"));
            vars.push(format!("CC_{key}"));
        }
        for name in &vars {
            println!("cargo:rerun-if-env-changed={name}");
        }
        let linker = vars.iter().find_map(|name| {
            env::var(name)
                .ok()
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty())
        });
        let mut rustc = Command::new(env::var_os("RUSTC").unwrap());
        if let Some(linker) = linker {
            rustc.arg("-C").arg(format!("linker={linker}"));
        }
        assert!(rustc
            .args([
                "--edition=2021",
                "--crate-type=cdylib",
                "--target",
                &target,
                "-Cpanic=abort",
                "-O",
                "bootstrap/lib.rs",
                "-o",
                &path
            ])
            .status()
            .unwrap()
            .success());
        println!("cargo:rustc-env=BPFTIME_FRIDA_BOOTSTRAP={path}");
        if arch == "x86_64" {
            println!("cargo:rustc-link-arg=-Wl,--wrap=ptrace");
        }
    }
}
