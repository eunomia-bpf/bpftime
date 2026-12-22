// SPDX-License-Identifier: MIT
#[path = "../tools/build/native.rs"]
mod native;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(provider)");
    println!("cargo:rustc-check-cfg=cfg(runtime)");
    let mut sources = vec![
        "native/bridge.cpp".into(),
        "ebpf-verifier/src/linux/linux_platform.cpp".into(),
    ];
    for dir in [
        "src",
        "src/crab",
        "src/crab_utils",
        "src/linux/gpl",
        "external/libbtf/libbtf",
    ] {
        let root = format!("ebpf-verifier/{dir}");
        println!("cargo:rerun-if-changed={root}");
        for entry in std::fs::read_dir(root).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "cpp") && !path.ends_with("ebpf_yaml.cpp") {
                sources.push(path);
            }
        }
    }
    sources.sort();
    native::archive(
        "prevail",
        "CXX",
        &[
            "-std=c++20",
            "-DSIZEOF_VOID_P=8",
            "-DSIZEOF_LONG=8",
            "-Iebpf-verifier/src",
            "-Iebpf-verifier/external",
            "-Iebpf-verifier/external/ELFIO",
            "-Iebpf-verifier/external/libbtf",
            "-Iebpf-verifier/external/libbtf/libbtf",
        ],
        &sources,
    );
    println!("cargo:rustc-link-lib=stdc++");
}
