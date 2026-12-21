// SPDX-License-Identifier: MIT
// Read the same repr(C) records as the runtime, as in perf_event_attach_impl.
use std::{env, fs, path::PathBuf};

fn main() {
    let mut types = String::new();
    for (file, names) in [
        ("ffi", ["BootstrapConfig", "ProgState"]),
        ("handler/table", ["MapAttr", "Handler"]),
    ] {
        let path = format!("../../runtime/src/{file}.rs");
        println!("cargo:rerun-if-changed={path}");
        let src = fs::read_to_string(path).unwrap();
        for name in names {
            let start = src.find(&format!("pub struct {name} {{")).unwrap();
            let (record, _) = src[start..].split_once("\n}").unwrap();
            if matches!(name, "MapAttr" | "Handler") {
                types.push_str("#[derive(Clone, Copy)]\n");
            }
            types.push_str(&format!("#[repr(C)]\n{record}\n}}\n"));
        }
    }
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(dir.join("abi.rs"), types).unwrap();
}
