// SPDX-License-Identifier: MIT
use bpftime_build as native;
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
    // Route uBPF diagnostics to bpftime_ubpf_log so runtime archives never import stdio.
    const LOG: &str = "#include <stdarg.h>\n#include <stdio.h>\nextern void bpftime_ubpf_log(const char *s, size_t n);\nstatic inline int bpftime_ubpf_vprintf(FILE *s, const char *f, ...) { char b[256]; va_list a; (void)s; va_start(a, f); int n = vsnprintf(b, sizeof(b), f, a); va_end(a); if (n > 0) bpftime_ubpf_log(b, (size_t)n < sizeof(b) ? (size_t)n : sizeof(b) - 1); return n; }\n#define fprintf bpftime_ubpf_vprintf\n#undef stderr\n#define stderr ((FILE *)0)\n";
    std::fs::write(out.join("ubpf_config.h"), LOG).expect("join");
    let include = format!("-I{}", out.display());
    let mut flags = vec!["-DNDEBUG", "-I../../third_party/ubpf/vm/inc", &include];
    if native::var("CARGO_CFG_TARGET_OS") == "macos" {
        flags.push("-I../../third_party/ubpf/vm/compat/macos");
    }
    native::archive("ubpf", "CC", &flags, &sources);
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rustc-check-cfg=cfg(coverage_build)");
    if std::env::var("CARGO_ENCODED_RUSTFLAGS").is_ok_and(|f| f.contains("instrument-coverage")) {
        println!("cargo:rustc-cfg=coverage_build");
    }
}
