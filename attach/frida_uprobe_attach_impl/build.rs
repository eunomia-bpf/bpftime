// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use bpftime_build::{link_frida, out, run, var};
use std::{env, fs, process::Command};

fn main() {
    if var("CARGO_CFG_TARGET_ARCH") == "riscv64" {
        return;
    }
    assert!(link_frida("gum", None), "Missing frida-gum. Run make deps.");
    let out = out();
    let rustc = env::var_os("RUSTC").expect("env");
    let target = var("TARGET");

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

    let mut cc = Command::new(bpftime_build::program("CC", "cc"));
    cc.current_dir(&out).arg("-shared");
    if var("CARGO_CFG_TARGET_OS") == "macos" {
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
        fs::write(out.join("fixture.ld"), ld).expect("join");
        cc.args(["-nostdlib", "-Wl,-T,fixture.ld", "-o", "fixture.so"]);
    }
    run(cc.arg("fixture.o"));
}
