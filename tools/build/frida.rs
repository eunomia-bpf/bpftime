// SPDX-License-Identifier: MIT
use crate::native::{link_static, out, run};
use std::{env, path::Path, process::Command};

pub fn link(kind: &str) {
    assert!(link_for(kind, None), "Missing frida-{kind}. Run make deps.");
}

// Scope Frida archive linking to one binary and tests so sibling binaries stay isolated.
pub fn link_bin(kind: &str, bin: &str) -> bool {
    link_for(kind, Some(bin))
}

fn link_for(kind: &str, bin: Option<&str>) -> bool {
    let cpu = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let arch = if cpu == "aarch64" { "arm64" } else { &cpu };
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let name = format!("frida-{kind}");
    // Frida 17 injection intermittently resumes the hijacked thread at an
    // invalid PC and crashes the target, so the injector stays on 16.1.2.
    let ver = if kind == "core" { "16.1.2" } else { "17.27.6" };
    let archive = format!("../../third_party/frida/{name}-devkit-{ver}-{os}-{arch}.tar.xz");
    println!("cargo:rerun-if-changed={archive}");
    if !Path::new(&archive).exists() {
        return false;
    }
    run(Command::new("tar").args(["-xf", &archive, "-C"]).arg(out()));
    let emit = |arg: &str, lib: &str| match bin {
        Some(bin) => {
            println!("cargo:rustc-link-arg-bin={bin}={arg}\ncargo:rustc-link-arg-tests={arg}")
        }
        None => println!("cargo:rustc-link-lib={lib}"),
    };
    if bin.is_some() {
        emit(&format!("{}/lib{name}.a", out().display()), "");
    } else {
        link_static(&name);
    }
    emit("-ldl", "dl");
    if os == "macos" {
        for fw in &["AppKit", "Foundation", "CoreFoundation"][usize::from(kind != "core")..] {
            emit(&format!("-Wl,-framework,{fw}"), &format!("framework={fw}"));
        }
        emit("-lbsm", "bsm");
        emit("-lresolv", "resolv");
    }
    true
}
