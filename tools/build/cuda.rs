// SPDX-License-Identifier: MIT
use std::{env, path::PathBuf, process::Command};

pub fn link() {
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let release = out
        .ancestors()
        .find(|d| d.ends_with("build"))
        .unwrap()
        .parent()
        .unwrap()
        .with_file_name("release");
    let arg = |s: &str| println!("cargo:rustc-link-arg={s}");
    println!("cargo:rerun-if-env-changed=BPFTIME_CUDA_ROOT");
    println!("cargo:rerun-if-env-changed=LLVM_CONFIG");
    let cuda = env::var("BPFTIME_CUDA_ROOT").unwrap_or_else(|_| "/usr/local/cuda".to_owned());
    for dir in ["lib64", "lib", "lib64/stubs", "lib/stubs"] {
        arg(&format!("-L{cuda}/{dir}"));
    }
    // Keep the ring buffer hook in consumers that only call it indirectly.
    arg("-Wl,-u,bpftime_gpu_poll_ringbuf");
    let dir = release.display();
    for file in ["nv.o", "ptxpass.o", "compiler.o", "libfrida-gum.a"] {
        let file = format!("{dir}/cuda/{file}");
        println!("cargo:rerun-if-changed={file}");
        arg(&file);
    }
    let llvm = Command::new(env::var_os("LLVM_CONFIG").unwrap_or_else(|| "llvm-config".into()))
        .args(["--ldflags", "--libs", "--system-libs"])
        .output()
        .unwrap();
    assert!(llvm.status.success());
    for flag in String::from_utf8(llvm.stdout).unwrap().split_whitespace() {
        arg(flag);
    }
    for lib in [
        "cuda",
        "cudart",
        "nvptxcompiler_static",
        "stdc++",
        "crypto",
        "elf",
        "z",
        "dl",
        "pthread",
    ] {
        arg(&format!("-l{lib}"));
    }
}
