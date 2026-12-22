use std::{env, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(runtime)");
    let out = env::var("OUT_DIR").unwrap();
    for path in ["native", "ebpf-verifier/src", "ebpf-verifier/external"] {
        println!("cargo:rerun-if-changed={path}");
    }
    for args in [
        &["-S", "native", "-B", &out, "-DCMAKE_BUILD_TYPE=Release"][..],
        &[
            "--build",
            &out,
            "--parallel",
            &env::var("NUM_JOBS").unwrap(),
        ],
    ] {
        assert!(Command::new("cmake").args(args).status().unwrap().success());
    }
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=prevail");
    println!("cargo:rustc-link-lib=stdc++");
}
