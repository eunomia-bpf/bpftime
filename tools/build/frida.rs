// SPDX-License-Identifier: MIT
use crate::native::{link_static, out, run};
use std::{env, path::Path, process::Command};

pub fn link(kind: &str) {
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let arch = if arch == "aarch64" { "arm64" } else { &arch };
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let name = format!("frida-{kind}");
    // Frida 17 injection intermittently resumes the hijacked thread at an
    // invalid PC and crashes the target, so the injector stays on 16.1.2.
    let version = if kind == "core" { "16.1.2" } else { "17.27.6" };
    let kit = format!("{name}-devkit-{version}-{os}-{arch}.tar.xz");
    let archive = format!("../../third_party/frida/{kit}");
    println!("cargo:rerun-if-changed={archive}");
    assert!(
        Path::new(&archive).exists(),
        "Missing {kit}. Run make deps before building offline."
    );

    run(Command::new("tar").args(["-xf", &archive, "-C"]).arg(out()));
    link_static(&name);
    println!("cargo:rustc-link-lib=dl");

    if os == "macos" {
        if kind == "core" {
            println!("cargo:rustc-link-lib=framework=AppKit");
        }
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=CoreFoundation");
        println!("cargo:rustc-link-lib=bsm");
        println!("cargo:rustc-link-lib=resolv");
    }
}
