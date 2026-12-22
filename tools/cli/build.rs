// SPDX-License-Identifier: MIT
#[path = "../../tools/build/frida.rs"]
mod frida;
use std::{env, process::Command};
fn main() {
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    if arch == "riscv64" {
        return;
    }
    println!("cargo:rustc-cfg=frida");
    frida::link("core");
    if env::var("CARGO_CFG_TARGET_OS").unwrap() == "linux" {
        let path = format!("{}/bootstrap.so", env::var("OUT_DIR").unwrap());
        println!("cargo:rerun-if-changed=bootstrap/lib.rs");
        assert!(Command::new(env::var_os("RUSTC").unwrap())
            .args([
                "--edition=2021",
                "--crate-type=cdylib",
                "--target",
                &env::var("TARGET").unwrap(),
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
