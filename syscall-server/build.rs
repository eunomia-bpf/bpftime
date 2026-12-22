// SPDX-License-Identifier: MIT
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(native_tests)");
    println!("cargo:rerun-if-env-changed=BPFTIME_TEST_RSP");
    if let Ok(path) = env::var("BPFTIME_TEST_RSP") {
        println!("cargo:rerun-if-changed={path}");
        println!("cargo:rustc-cfg=native_tests");
        println!("cargo:rustc-link-arg=@{path}");
    }
    println!("cargo:rerun-if-env-changed=DEFAULT_LOGGER_OUTPUT_PATH");
    println!(
        "cargo:rustc-env=DEFAULT_LOGGER_OUTPUT_PATH={}",
        env::var("DEFAULT_LOGGER_OUTPUT_PATH").unwrap_or_default()
    );
    let script = "../cmake/generate_syscall_id_table.sh";
    println!("cargo:rerun-if-changed={script}");
    println!("cargo:rerun-if-env-changed=CC");
    let table = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("syscalls");
    assert!(Command::new("bash")
        .arg(script)
        .arg(&table)
        .status()
        .unwrap()
        .success());

    // Import the runtime's ABI records from their owner, as the perf backend does.
    let mut types = String::new();
    for (file, names) in [
        ("handler/table", "MapAttr Handler"),
        (
            "ffi",
            "RuntimeConfig ProgState HelperEntry HelperTls StackBounds ProbeWindow PerfSample",
        ),
    ] {
        let path = format!("../runtime/src/{file}.rs");
        println!("cargo:rerun-if-changed={path}");
        let src = std::fs::read_to_string(path).unwrap();
        for name in names.split_whitespace() {
            if name == "HelperEntry" && env::var_os("CARGO_FEATURE_VERIFIER").is_none() {
                continue;
            }
            let (_, fields) = src.split_once(&format!("{name} {{")).unwrap();
            let (fields, _) = fields.split_once('}').unwrap();
            if name == "MapAttr" {
                types.push_str("#[derive(Clone, Copy)]\n");
            }
            types.push_str(&format!("#[repr(C)]\npub struct {name} {{{fields}}}\n"));
        }
    }
    std::fs::write(table.with_file_name("abi.rs"), types).unwrap();
}
