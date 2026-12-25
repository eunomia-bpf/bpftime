// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use bpftime_build::native::{out, run};
use std::{env, fs, process::Command};

fn main() {
    if env::var("CARGO_CFG_TARGET_ARCH").unwrap() == "riscv64" {
        return;
    }
    bpftime_build::frida::link("gum");
    let out = out();
    let rustc = env::var_os("RUSTC").unwrap();
    let target = env::var("TARGET").unwrap();

    // Only the trace chain should have frame records. The stripped shared
    // object exercises the fallback when unwind information is unavailable.
    for (name, frames) in [("trace", "yes"), ("fixture", "no")] {
        let source = format!("tests/{name}.rs");
        println!("cargo:rerun-if-changed={source}");
        run(Command::new(&rustc)
            .args(["--target", &target, "--edition=2021", "--crate-type=lib"])
            .args(["--emit=obj", "-O", "-Cpanic=abort", "--out-dir"])
            .arg(&out)
            .arg(format!("-Cforce-unwind-tables={frames}"))
            .arg(format!("-Cforce-frame-pointers={frames}"))
            .arg(source));
    }
    println!("cargo:rustc-link-arg-tests={}/trace.o", out.display());

    let mut cc = Command::new(env::var_os("CC").unwrap_or_else(|| "cc".into()));
    cc.current_dir(&out).arg("-shared");
    if env::var("CARGO_CFG_TARGET_OS").unwrap() == "macos" {
        // Let dlsym find probe_target in the test executable.
        println!("cargo:rustc-link-arg-tests=-Wl,-export_dynamic");
        // Symbol lookup uses RTLD_NOLOAD, so keep the framework loaded.
        println!("cargo:rustc-link-arg-tests=-Wl,-needed_framework,CoreFoundation");
        cc.args(["-o", "fixture.dylib"]);
    } else {
        // The module-offset checks expect code file offsets to match virtual offsets.
        println!("cargo:rustc-link-arg-tests=-Wl,-z,separate-code");
        // Discard linker-generated unwind sections as well as startup objects.
        let ld = "SECTIONS { /DISCARD/ : { *(.eh_frame*) } } INSERT AFTER .text;\n";
        fs::write(out.join("fixture.ld"), ld).unwrap();
        cc.args(["-nostdlib", "-Wl,-T,fixture.ld", "-o", "fixture.so"]);
    }
    run(cc.arg("fixture.o"));
}
