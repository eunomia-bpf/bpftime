// SPDX-License-Identifier: MIT
use std::{env, path::PathBuf};

pub fn profile() -> PathBuf {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    out.ancestors()
        .find(|d| d.ends_with("build"))
        .unwrap()
        .parent()
        .unwrap()
        .to_owned()
}

// Rust crate identifiers cannot contain the hyphens in the installed ABI.
pub fn library(name: &str) {
    let ext = if env::var("CARGO_CFG_TARGET_OS").unwrap() == "macos" {
        "dylib"
    } else {
        "so"
    };
    let target = format!("lib{}.{ext}", env::var("CARGO_PKG_NAME").unwrap());
    let path = profile().join(format!("lib{name}.{ext}"));
    if path.read_link().ok().as_deref() != Some(std::path::Path::new(&target)) {
        std::os::unix::fs::symlink(target, path).unwrap();
    }
    if ext == "so" {
        println!("cargo:rustc-link-arg-cdylib=-Wl,-Bsymbolic");
        println!("cargo:rustc-link-arg-cdylib=-Wl,-z,defs");
    }
}
