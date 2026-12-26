// SPDX-License-Identifier: MIT
use std::{env, process::Command};

pub fn link() {
    link_for("");
}

// Scope CUDA/frida-gum link flags to one binary so sibling binaries avoid frida-core clashes.
pub fn link_bin(bin: &str) {
    link_for(&format!("-bin={bin}"));
}

fn link_for(scope: &str) {
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let release = crate::output::profile().with_file_name("release");
    let arg = |s: &str| println!("cargo:rustc-link-arg{scope}={s}");
    println!("cargo:rerun-if-env-changed=BPFTIME_CUDA_ROOT");
    let cuda = env::var("BPFTIME_CUDA_ROOT").unwrap_or_else(|_| "/usr/local/cuda".to_owned());
    for dir in ["lib64", "lib", "lib64/stubs", "lib/stubs"] {
        arg(&format!("-L{cuda}/{dir}"));
    }
    // Extract the initializer even when maps are used before any CUDA call.
    arg("-Wl,-u,bpftime_nv_init");
    let dir = release.display();
    for file in ["ptxpass.o", "compiler.o", "libfrida-gum.a"] {
        let file = format!("{dir}/cuda/{file}");
        println!("cargo:rerun-if-changed={file}");
        arg(&file);
    }
    let llvm = Command::new(crate::native::program("LLVM_CONFIG", "llvm-config"))
        .args(["--ldflags", "--libs", "--system-libs"])
        .output()
        .unwrap();
    assert!(llvm.status.success());
    for flag in String::from_utf8(llvm.stdout).unwrap().split_whitespace() {
        arg(flag);
    }
    // Link static nvPTXCompiler directly (no separate compiler `.so`).
    arg("-l:libnvptxcompiler_static.a");
    for lib in [
        "cuda", "cudart", "stdc++", "crypto", "elf", "z", "m", "dl", "pthread", "rt", "gcc_s",
        "gcc", "c",
    ] {
        arg(&format!("-l{lib}"));
    }
}
