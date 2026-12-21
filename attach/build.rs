// SPDX-License-Identifier: MIT
use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    if env::var_os("CARGO_FEATURE_SYSCALL_TRACE").is_none()
        || env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux")
    {
        return;
    }
    let generator = "../cmake/generate_syscall_id_table.sh";
    println!("cargo:rerun-if-changed={generator}");
    println!("cargo:rerun-if-env-changed=CC");
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let header = dir.join("syscall_id_list.h");
    assert!(Command::new("bash")
        .args([generator])
        .arg(&header)
        .status()
        .unwrap()
        .success());
    let text = fs::read_to_string(header).unwrap();
    let mut table = String::from("static CALLS: &[(&str, i32)] = &[\n");
    let mut special = String::new();
    for (name, value) in text.lines().filter_map(|s| s.split_once(' ')) {
        if let Ok(nr) = value.parse::<i32>() {
            let name = if name == "umount2" { "umount" } else { name };
            table.push_str(&format!("({name:?}, {nr}),\n"));
            if matches!(
                name,
                "clone" | "clone3" | "fork" | "vfork" | "exit" | "exit_group" | "accept" | "gettid"
            ) {
                special.push_str(&format!("pub const {}: i32 = {nr};\n", name.to_uppercase()));
            }
        }
    }
    table.push_str("];\n");
    for name in ["FORK", "VFORK", "CLONE3", "ACCEPT"] {
        if !special.contains(&format!("const {name}:")) {
            special.push_str(&format!("pub const {name}: i32 = -2;\n"));
        }
    }
    fs::write(dir.join("syscalls.rs"), table + &special).unwrap();
}
