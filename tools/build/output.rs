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
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let ext = if os == "macos" { "dylib" } else { "so" };
    let target = format!("lib{}.{ext}", env::var("CARGO_PKG_NAME").unwrap());
    let path = profile().join(format!("lib{name}.{ext}"));
    if path.read_link().ok().as_deref() != Some(std::path::Path::new(&target)) {
        std::os::unix::fs::symlink(target, path).unwrap();
    }
    if ext == "so" {
        // libstd still references _Unwind_* with panic=abort. rustc puts
        // native archives before libstd and its implicit -lgcc_s.
        if os == "linux"
            && name != "bpftime-syscall-backends"
            && env::var("CARGO_CFG_TARGET_ENV").unwrap() == "gnu"
        {
            println!("cargo:rustc-link-lib=static:-bundle,+whole-archive=gcc_eh");
            println!("cargo:rustc-link-lib=static:-bundle=gcc");
            // Without LTO, __clear_cache can first appear after ld scans libgcc.a.
            if env::var("CARGO_CFG_TARGET_ARCH").unwrap() == "aarch64" {
                println!("cargo:rustc-link-arg-cdylib=-Wl,--undefined=__clear_cache");
            }
        }
        println!("cargo:rustc-link-arg-cdylib=-Wl,--as-needed,-Bsymbolic");
        println!("cargo:rustc-link-arg-cdylib=-Wl,-z,defs");
    }
}
