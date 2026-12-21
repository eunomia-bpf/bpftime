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
            let (_, fields) = src.split_once(&format!("{name} {{")).unwrap();
            let (fields, _) = fields.split_once('}').unwrap();
            if matches!(name, "MapAttr" | "Handler") {
                types.push_str("#[derive(Clone, Copy)]\n");
            }
            types.push_str(&format!("#[repr(C)]\npub struct {name} {{\n"));
            for field in fields.split(',').map(str::trim).filter(|f| !f.is_empty()) {
                let field = field.trim_start_matches("pub(crate) ");
                types.push_str(&format!("pub(crate) {field},\n"));
            }
            types.push_str("}\n");
        }
    }
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(dir.join("abi.rs"), types).unwrap();
}
