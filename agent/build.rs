// SPDX-License-Identifier: MIT
fn main() {
    bpftime_build::link_cuda(None);
    // Features are additive. An explicit backend takes priority over the default.
    use bpftime_build::var;
    let (os, arch) = (var("CARGO_CFG_TARGET_OS"), var("CARGO_CFG_TARGET_ARCH"));
    let backend = match (os.as_str(), arch.as_str()) {
        ("macos", _) => "frida",
        ("linux", "riscv64") => "trap",
        _ if cfg!(feature = "bpftime_frida") => "frida",
        _ if cfg!(feature = "bpftime_trap") => "trap",
        ("linux", "x86_64" | "aarch64") if cfg!(feature = "bpftime_inline_hook") => "inline",
        _ => "none",
    };
    bpftime_build::library("bpftime-agent");
    let d = bpftime_build::profile().display().to_string();
    println!(r#"cargo:rustc-check-cfg=cfg(uprobe, values("inline", "frida", "trap", "none"))"#);
    println!("cargo:rustc-cfg=uprobe=\"{backend}\"");
    println!("cargo:rustc-env=PRELOAD={d}/libbpftime-agent.so");
    if os != "linux" || !cfg!(feature = "uprobes") {
        return;
    }
    println!("cargo:rustc-env=TRANSFORMER={d}/libbpftime-agent-transformer.so");
    let cc = bpftime_build::program("CC", "cc");
    let out = var("OUT_DIR");
    let build = |name: &str, flags: &[&str]| {
        let (src, path) = (format!("test/assets/{name}.c"), format!("{out}/{name}.so"));
        println!("cargo:rerun-if-changed={src}\ncargo:rustc-env={name}={path}");
        let mut cmd = std::process::Command::new(&cc);
        bpftime_build::run(cmd.arg(src).args(flags).arg("-o").arg(path));
    };
    let helper = ["-ldl", "-pthread", "-Wl,-rpath,$ORIGIN"];
    build("agent_dlopen_helper", &helper);
    build("agent_dlopen_target", &["-shared", "-fPIC"]);
    build("transformer_pthread_key_helper", &["-pthread"]);
}
