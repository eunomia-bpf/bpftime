// SPDX-License-Identifier: MIT
#[path = "../../tools/build/native.rs"]
mod native;
fn main() {
    if cfg!(feature = "native-tests") {
        println!("cargo:rustc-link-arg=-Wl,--wrap=ubpf_create,--wrap=ubpf_destroy");
    }
    let root = std::path::Path::new("../../third_party/ubpf/vm");
    println!("cargo:rerun-if-changed={}", root.display());
    let sources: Vec<_> = [
        "instruction_valid",
        "jit",
        "jit_arm64",
        "jit_support",
        "jit_x86_64",
        "loader",
        "safe",
        "vm",
    ]
    .map(|s| root.join(format!("ubpf_{s}.c")))
    .into();
    let out = native::out();
    let mut defines = String::from("#define UBPF_HAS_ELF_H 1\n");
    let include = format!("-I{}", out.display());
    let mut flags = vec!["-I../../third_party/ubpf/vm/inc", &include];
    if std::env::var("CARGO_CFG_TARGET_OS").unwrap() == "macos" {
        flags.extend([
            "-I../../third_party/ubpf/vm/compat/macos",
            "-I../../third_party/ubpf/compat/macOS",
        ]);
        defines.push_str("#define UBPF_HAS_ELF_H_COMPAT 1\n");
    }
    std::fs::write(out.join("ubpf_config.h"), defines).unwrap();
    native::archive("ubpf", "CC", &flags, &sources);
    println!("cargo:rustc-link-lib=m");
}
