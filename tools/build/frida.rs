// SPDX-License-Identifier: MIT
use crate::native::{link_static, out, run};
use std::{env, path::Path, process::Command};

pub fn link(kind: &str) {
    link_for(kind, None);
}

// Scope Frida archive linking to one binary and tests so sibling binaries stay isolated.
pub fn link_bin(kind: &str, bin: &str) {
    link_for(kind, Some(bin));
}

fn link_for(kind: &str, bin: Option<&str>) {
    let a = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let arch = if a == "aarch64" { "arm64" } else { &a };
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let name = format!("frida-{kind}");
    // Frida 17 injection intermittently resumes the hijacked thread at an
    // invalid PC and crashes the target, so the injector stays on 16.1.2.
    let ver = if kind == "core" { "16.1.2" } else { "17.27.6" };
    let kit = format!("{name}-devkit-{ver}-{os}-{arch}.tar.xz");
    let archive = format!("../../third_party/frida/{kit}");
    println!("cargo:rerun-if-changed={archive}");
    assert!(
        Path::new(&archive).exists(),
        "Missing {kit}. Run make deps."
    );
    run(Command::new("tar").args(["-xf", &archive, "-C"]).arg(out()));
    let emit = |a: &str, v: &str| match bin {
        Some(t) => println!("cargo:rustc-link-arg-bin={t}={a}\ncargo:rustc-link-arg-tests={a}"),
        None => println!("cargo:rustc-link-lib={v}"),
    };
    if bin.is_some() {
        emit(&format!("{}/lib{name}.a", out().display()), "");
    } else {
        link_static(&name);
    }
    emit("-ldl", "dl");
    if os == "macos" {
        let fws: &[&str] = if kind == "core" {
            &["AppKit", "Foundation", "CoreFoundation"]
        } else {
            &["Foundation", "CoreFoundation"]
        };
        for fw in fws {
            emit(&format!("-Wl,-framework,{fw}"), &format!("framework={fw}"));
        }
        emit("-lbsm", "bsm");
        emit("-lresolv", "resolv");
    }
}
