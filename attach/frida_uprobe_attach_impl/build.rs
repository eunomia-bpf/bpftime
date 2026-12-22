// SPDX-License-Identifier: MIT
#[path = "../../tools/build/frida.rs"]
mod frida;
use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    if env::var("CARGO_CFG_TARGET_ARCH").unwrap() == "riscv64" {
        return;
    }
    frida::link("gum");
    for cfg in ["frida", "trap", "llvm"] {
        println!("cargo:rustc-check-cfg=cfg({cfg})");
    }
    println!("cargo:rustc-cfg=frida");
    println!("cargo:rerun-if-changed=test/fixture.rs");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    // Only the trace chain should have frame records. The stripped shared
    // object exercises the fallback when unwind information is unavailable.
    println!("cargo:rerun-if-changed=test/trace.rs");
    for (name, frames) in [("trace", "yes"), ("fixture", "no")] {
        assert!(Command::new(env::var_os("RUSTC").unwrap())
            .arg("--target")
            .arg(env::var_os("TARGET").unwrap())
            .args([
                "--edition=2021",
                "--crate-type=lib",
                "--emit=obj",
                "-O",
                "-Cpanic=abort"
            ])
            .arg(format!("-Cforce-unwind-tables={frames}"))
            .arg(format!("-Cforce-frame-pointers={frames}"))
            .arg(format!("test/{name}.rs"))
            .arg("-o")
            .arg(out.join(format!("{name}.o")))
            .status()
            .unwrap()
            .success());
    }
    println!("cargo:rustc-link-arg-tests={}/trace.o", out.display());
    let mut cc = Command::new(env::var_os("CC").unwrap_or_else(|| "cc".into()));
    cc.current_dir(&out).arg("-shared");
    if env::var("CARGO_CFG_TARGET_OS").unwrap() == "macos" {
        // Symbol lookup uses RTLD_NOLOAD, so keep the framework loaded.
        println!("cargo:rustc-link-arg-tests=-Wl,-needed_framework,CoreFoundation");
        cc.args(["-o", "fixture.dylib"]);
    } else {
        // The module-offset checks expect code file offsets to match virtual offsets.
        println!("cargo:rustc-link-arg-tests=-Wl,-z,separate-code");
        // Discard linker-generated unwind sections as well as startup objects.
        fs::write(
            out.join("fixture.ld"),
            "SECTIONS { /DISCARD/ : { *(.eh_frame*) } } INSERT AFTER .text;\n",
        )
        .unwrap();
        cc.args(["-nostdlib", "-Wl,-T,fixture.ld", "-o", "fixture.so"]);
    }
    assert!(cc.arg("fixture.o").status().unwrap().success());
}
