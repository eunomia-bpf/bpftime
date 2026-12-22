// SPDX-License-Identifier: MIT
#[path = "../../tools/build/native.rs"]
mod native;
fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").unwrap() != "linux" {
        return;
    }
    let root = "../../third_party/libbpf/src";
    println!("cargo:rerun-if-changed={root}");
    println!("cargo:rerun-if-changed=../../third_party/libbpf/include");
    let mut sources: Vec<_> = std::fs::read_dir(root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "c"))
        .collect();
    sources.sort();
    native::archive(
        "bpf",
        "CC",
        &[
            "-fvisibility=hidden",
            "-I../../third_party/libbpf/include",
            "-I../../third_party/libbpf/include/uapi",
        ],
        &sources,
    );
    println!("cargo:rustc-link-lib=elf");
    println!("cargo:rustc-link-lib=z");
}
