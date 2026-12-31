// SPDX-License-Identifier: MIT

fn main() {
    let mut sources = vec!["native/bridge.cpp".into()];
    for dir in
        "src src/crab src/crab_utils src/linux src/linux/gpl external/libbtf/libbtf".split(' ')
    {
        let root = format!("ebpf-verifier/{dir}");
        println!("cargo:rerun-if-changed={root}");
        for entry in std::fs::read_dir(root).expect("dir") {
            let path = entry.expect("entry").path();
            if path.extension().is_some_and(|e| e == "cpp") && !path.ends_with("ebpf_yaml.cpp") {
                sources.push(path);
            }
        }
    }
    sources.sort();
    let flags = [
        "-std=c++20",
        "-DSIZEOF_VOID_P=8",
        "-DSIZEOF_LONG=8",
        "-Iebpf-verifier/src",
        "-Iebpf-verifier/external",
        "-Iebpf-verifier/external/ELFIO",
        "-Iebpf-verifier/external/libbtf",
        "-Iebpf-verifier/external/libbtf/libbtf",
    ];
    bpftime_build::archive("prevail", "CXX", &flags, &sources);
    println!("cargo:rustc-link-lib=stdc++");
}
