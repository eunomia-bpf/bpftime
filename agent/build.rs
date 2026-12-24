// SPDX-License-Identifier: MIT
fn main() {
    bpftime_build::cuda::link();
    bpftime_build::output::library("bpftime-agent");
    let profile = bpftime_build::output::profile();
    let dir = profile.display();
    println!("cargo:rustc-env=PRELOAD={dir}/libbpftime-agent.so");
    if !cfg!(feature = "uprobes") {
        return;
    }

    println!("cargo:rustc-env=TRANSFORMER={dir}/libbpftime-agent-transformer.so");
    let cc = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let out = std::env::var("OUT_DIR").unwrap();
    for (var, name, flags) in [
        (
            "HELPER",
            "agent_dlopen_helper",
            &["-ldl", "-Wl,-rpath,$ORIGIN"][..],
        ),
        ("TARGET_LIB", "agent_dlopen_target", &["-shared", "-fPIC"]),
        (
            "PTHREAD_HELPER",
            "transformer_pthread_key_helper",
            &["-pthread"],
        ),
    ] {
        let src = format!("test/assets/{name}.c");
        println!("cargo:rerun-if-changed={src}");
        let path = format!("{out}/{name}.so");
        let mut cmd = std::process::Command::new(&cc);
        cmd.arg(src).args(flags).arg("-o").arg(&path);
        assert!(cmd.status().unwrap().success());
        println!("cargo:rustc-env={var}={path}");
    }
}
