// SPDX-License-Identifier: MIT
use std::{env, fs, path::PathBuf, process::Command};

pub fn out() -> PathBuf {
    env::var_os("OUT_DIR").unwrap().into()
}

pub fn run(cmd: &mut Command) {
    assert!(cmd.status().unwrap().success(), "{cmd:?}");
}

pub(super) fn program(key: &str, default: &str) -> std::ffi::OsString {
    println!("cargo:rerun-if-env-changed={key}");
    env::var_os(key).unwrap_or_else(|| default.into())
}

pub fn archive(name: &str, compiler: &str, flags: &[&str], sources: &[PathBuf]) {
    let dir = out();
    let lib = dir.join(format!("lib{name}.a"));
    let mut objects = Vec::with_capacity(sources.len());
    let default = if compiler == "CC" { "cc" } else { "c++" };
    let cc = program(compiler, default);
    let jobs = env::var("NUM_JOBS").unwrap().parse().unwrap();
    let opt = format!("-O{}", env::var("OPT_LEVEL").unwrap());

    for chunk in sources.chunks(jobs) {
        std::thread::scope(|scope| {
            for src in chunk {
                println!("cargo:rerun-if-changed={}", src.display());
                let obj = dir.join(format!("{name}-{}.o", objects.len()));
                let mut cmd = Command::new(&cc);
                cmd.args([&opt, "-fPIC", "-c"]).args(flags);
                cmd.arg(src).arg("-o").arg(&obj);
                objects.push(obj);
                scope.spawn(move || run(&mut cmd));
            }
        });
    }

    if lib.exists() {
        fs::remove_file(&lib).unwrap();
    }
    let ar = program("AR", "ar");
    run(Command::new(ar).arg("crs").arg(lib).args(objects));
    link_static(name);
}

pub(super) fn link_static(name: &str) {
    println!("cargo:rustc-link-search=native={}", out().display());
    println!("cargo:rustc-link-lib=static={name}");
}
