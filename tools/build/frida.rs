// SPDX-License-Identifier: MIT
use std::{env, path::PathBuf, process::Command};

pub fn link(kind: &str) {
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let arch = if arch == "aarch64" { "arm64" } else { &arch };
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let name = format!("frida-{kind}");
    // Frida 17 injection intermittently resumes the hijacked thread at an
    // invalid PC and crashes the target, so the injector stays on 16.1.2.
    let version = if kind == "core" { "16.1.2" } else { "17.27.6" };
    let kit = format!("{name}-devkit-{version}-{os}-{arch}.tar.xz");
    let archive = PathBuf::from("../../third_party/frida").join(&kit);
    println!("cargo:rerun-if-changed={}", archive.display());
    assert!(
        archive.exists(),
        "Missing {kit}. Run make deps before building offline."
    );
    let out = env::var("OUT_DIR").unwrap();
    assert!(Command::new("tar")
        .arg("-xf")
        .arg(archive)
        .args(["-C", &out])
        .status()
        .unwrap()
        .success());
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static={name}");
    println!("cargo:rustc-link-lib=dl");
    if os == "macos" {
        if kind == "core" {
            println!("cargo:rustc-link-lib=framework=AppKit");
        }
        for lib in [
            "framework=Foundation",
            "framework=CoreFoundation",
            "bsm",
            "resolv",
        ] {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
}
