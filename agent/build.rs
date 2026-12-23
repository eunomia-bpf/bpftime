// SPDX-License-Identifier: MIT
fn main() {
    bpftime_build::cuda::link();
    if cfg!(feature = "uprobes") {
        fixtures();
    }
    bpftime_build::output::library("bpftime-agent");
    println!(
        "cargo:rustc-env=PRELOAD={}/libbpftime-agent.so",
        bpftime_build::output::profile().display()
    );
}

fn fixtures() {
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
        assert!(
            std::process::Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
                .arg(src)
                .args(flags)
                .arg("-o")
                .arg(&path)
                .status()
                .unwrap()
                .success()
        );
        println!("cargo:rustc-env={var}={path}");
    }
    println!(
        "cargo:rustc-env=TRANSFORMER={}/libbpftime-agent-transformer.so",
        bpftime_build::output::profile().display()
    );
}
