// SPDX-License-Identifier: MIT
// Reuse the runtime's repr(C) records without linking a second runtime.
use std::{env, fs, path::PathBuf};

fn main() {
    let base = env!("CARGO_PKG_NAME") == "bpftime_attach_base";
    if env::var_os("CARGO_FEATURE_NATIVE_TESTS").is_some() {
        println!("cargo:rerun-if-env-changed=BPFTIME_TEST_RSP");
        if let Ok(rsp) = env::var("BPFTIME_TEST_RSP") {
            println!("cargo:rerun-if-changed={rsp}");
            println!("cargo:rustc-link-arg-tests=@{rsp}");
        }
    } else if base {
        return;
    }
    let mut types = String::new();
    for (file, names) in [
        (
            "ffi",
            "RuntimeConfig PerfSample HelperTls StackBounds ProbeWindow PerfMapping AsyncRule AsyncFrame",
        ),
        ("handler/table", "MapAttr Handler PerfData"),
        ("shm/async_ring", "AsyncSlot AsyncRing"),
    ] {
        let path = format!("../../runtime/src/{file}.rs");
        println!("cargo:rerun-if-changed={path}");
        let src = fs::read_to_string(path).unwrap();
        for name in names.split_whitespace() {
            if name == "RuntimeConfig" && !base {
                continue;
            }
            let (_, fields) = src.split_once(&format!("{name} {{")).unwrap();
            let (fields, _) = fields.split_once('}').unwrap();
            types.push_str(&format!("#[repr(C)]\npub struct {name} {{{fields}}}\n"));
        }
    }
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(dir.join("abi.rs"), types).unwrap();
}
