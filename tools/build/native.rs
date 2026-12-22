// SPDX-License-Identifier: MIT
use std::{env, fs, path::PathBuf, process::Command};

pub fn out() -> PathBuf {
    env::var_os("OUT_DIR").unwrap().into()
}

pub fn run(cmd: &mut Command) {
    assert!(cmd.status().unwrap().success(), "{cmd:?}");
}

pub fn archive(name: &str, compiler: &str, flags: &[&str], sources: &[PathBuf]) {
    let dir = out();
    let lib = dir.join(format!("lib{name}.a"));
    let objects: Vec<_> = (0..sources.len())
        .map(|i| dir.join(format!("{name}-{i}.o")))
        .collect();
    println!("cargo:rerun-if-env-changed={compiler}");
    println!("cargo:rerun-if-env-changed=AR");
    let cc =
        env::var_os(compiler).unwrap_or_else(|| if compiler == "CC" { "cc" } else { "c++" }.into());
    let jobs = env::var("NUM_JOBS").unwrap().parse().unwrap();
    let inputs: Vec<_> = sources.iter().zip(&objects).collect();
    for chunk in inputs.chunks(jobs) {
        std::thread::scope(|s| {
            for &(src, obj) in chunk {
                println!("cargo:rerun-if-changed={}", src.display());
                let mut cmd = Command::new(&cc);
                cmd.arg(format!("-O{}", env::var("OPT_LEVEL").unwrap()))
                    .args(["-fPIC", "-c"])
                    .args(flags)
                    .arg(src)
                    .arg("-o")
                    .arg(obj);
                s.spawn(move || run(&mut cmd));
            }
        });
    }
    if lib.exists() {
        fs::remove_file(&lib).unwrap();
    }
    run(
        Command::new(env::var_os("AR").unwrap_or_else(|| "ar".into()))
            .arg("crs")
            .arg(lib)
            .args(objects),
    );
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static={name}");
}
