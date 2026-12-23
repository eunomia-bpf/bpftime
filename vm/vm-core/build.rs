// SPDX-License-Identifier: MIT
#[path = "../../tools/build/native.rs"]
mod native;
fn main() {
    let root = std::path::Path::new("../../third_party/ubpf/vm");
    println!("cargo:rerun-if-changed={}", root.display());
    // Only bytecode reaches uBPF. Native objects use the checked Rust ELF reader.
    let sources = [
        "instruction_valid",
        "jit",
        "jit_arm64",
        "jit_support",
        "jit_x86_64",
        "safe",
        "vm",
    ]
    .map(|s| root.join(format!("ubpf_{s}.c")));
    let out = native::out();
    std::fs::write(out.join("ubpf_config.h"), "").unwrap();
    let include = format!("-I{}", out.display());
    let mut flags = vec!["-I../../third_party/ubpf/vm/inc", &include];
    if std::env::var("CARGO_CFG_TARGET_OS").unwrap() == "macos" {
        flags.push("-I../../third_party/ubpf/vm/compat/macos");
    }
    native::archive("ubpf", "CC", &flags, &sources);
    println!("cargo:rustc-link-lib=m");
}
