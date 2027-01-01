// SPDX-License-Identifier: MIT
use std::{env, fs, path::Path, path::PathBuf, process::Command};

pub fn var(key: &str) -> String {
    env::var(key).expect(key)
}
pub fn out() -> PathBuf {
    env::var_os("OUT_DIR").expect("OUT_DIR").into()
}
pub fn run(cmd: &mut Command) {
    assert!(cmd.status().expect("status").success(), "{cmd:?}");
}
pub fn program(key: &str, default: &str) -> std::ffi::OsString {
    println!("cargo:rerun-if-env-changed={key}");
    env::var_os(key).unwrap_or_else(|| default.into())
}
fn link_static(name: &str) {
    println!(
        "cargo:rustc-link-search=native={}\ncargo:rustc-link-lib=static={name}",
        out().display()
    );
}
pub fn profile() -> PathBuf {
    // The number of components between build and out varies across Cargo layouts.
    let dir = out();
    dir.ancestors()
        .find(|d| d.ends_with("build"))
        .and_then(Path::parent)
        .expect("profile")
        .to_owned()
}
// Rust crate identifiers cannot contain the hyphens in the installed ABI.
pub fn library(name: &str) {
    let os = var("CARGO_CFG_TARGET_OS");
    let ext = if os == "macos" { "dylib" } else { "so" };
    let target = format!("lib{}.{ext}", var("CARGO_PKG_NAME"));
    let path = profile().join(format!("lib{name}.{ext}"));
    if path.read_link().ok().as_deref() != Some(Path::new(&target)) {
        std::os::unix::fs::symlink(target, path).expect("symlink");
    }
    if ext == "so" {
        println!("cargo:rustc-link-arg-cdylib=-Wl,--as-needed,-Bsymbolic");
        if os == "linux" && var("CARGO_CFG_TARGET_ENV") == "gnu" {
            if name != "bpftime-syscall-backends" {
                println!("cargo:rustc-link-arg-cdylib=-Wl,--start-group,-Bstatic,--whole-archive,-lgcc_eh,--no-whole-archive,-lgcc,-Bdynamic,-lc,-lpthread,-ldl,-lm,-lrt,--end-group");
            } else {
                for lib in ["c", "pthread", "dl", "m", "rt"] {
                    println!("cargo:rustc-link-lib={lib}");
                }
            }
        }
        println!("cargo:rustc-link-arg-cdylib=-Wl,-z,defs");
    }
}
// Scope CUDA link flags to a binary (`Some(bin)`) or whole crate (`None`).
pub fn link_cuda(bin: Option<&str>) {
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let scope = bin.map_or(String::new(), |name| format!("-bin={name}"));
    let release = profile().with_file_name("release");
    let arg = |flag: &str| println!("cargo:rustc-link-arg{scope}={flag}");
    println!("cargo:rerun-if-env-changed=BPFTIME_CUDA_ROOT");
    let cuda = env::var("BPFTIME_CUDA_ROOT").unwrap_or_else(|_| "/usr/local/cuda".to_owned());
    for dir in ["lib64", "lib", "lib64/stubs", "lib/stubs"] {
        arg(&format!("-L{cuda}/{dir}"));
    }
    // Extract the initializer even when maps are used before any CUDA call.
    arg("-Wl,-u,bpftime_nv_init");
    let dir = release.display();
    for file in ["ptxpass.o", "compiler.o"] {
        let file = format!("{dir}/cuda/{file}");
        println!("cargo:rerun-if-changed={file}");
        arg(&file);
    }
    let mut llvm_cmd = Command::new(program("LLVM_CONFIG", "llvm-config"));
    let llvm = llvm_cmd
        .args(["--ldflags", "--libs", "--system-libs"])
        .output()
        .expect("llvm-config");
    assert!(llvm.status.success());
    let flags = String::from_utf8(llvm.stdout).expect("utf8");
    for flag in flags.split_whitespace() {
        arg(flag);
    }
    // Link static nvPTXCompiler directly (no separate compiler `.so`).
    arg("-l:libnvptxcompiler_static.a");
    for lib in "cuda cudart stdc++ crypto elf z m dl pthread rt gcc_s gcc c".split(' ') {
        arg(&format!("-l{lib}"));
    }
}

// Link only the CUDA driver/runtime for agent and syscall-server cdylibs.
// PTX compilation and LLVM helpers belong to the separate `bpftime cuda-patch` binary.
pub fn link_cuda_runtime() {
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    println!("cargo:rerun-if-env-changed=BPFTIME_CUDA_ROOT");
    let cuda = env::var("BPFTIME_CUDA_ROOT").unwrap_or_else(|_| "/usr/local/cuda".to_owned());
    for dir in ["lib64", "lib", "lib64/stubs", "lib/stubs"] {
        println!("cargo:rustc-link-search=native={cuda}/{dir}");
    }
    println!("cargo:rustc-link-arg=-Wl,-u,bpftime_nv_init");
    println!("cargo:rustc-link-lib=dylib=cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
}
// Link Frida archive into one binary (`Some(bin)`) or crate (`None`); returns false if missing.
pub fn link_frida(kind: &str, bin: Option<&str>) -> bool {
    let (cpu, os) = (var("CARGO_CFG_TARGET_ARCH"), var("CARGO_CFG_TARGET_OS"));
    let arch = if cpu == "aarch64" { "arm64" } else { &cpu };
    let name = format!("frida-{kind}");
    // Frida 17 injection intermittently resumes the hijacked thread at an
    // invalid PC and crashes the target, so the injector stays on 16.1.2.
    let ver = if kind == "core" { "16.1.2" } else { "17.27.6" };
    let archive = format!("../../third_party/frida/{name}-devkit-{ver}-{os}-{arch}.tar.xz");
    println!("cargo:rerun-if-changed={archive}");
    if !Path::new(&archive).exists() {
        return false;
    }
    run(Command::new("tar").args(["-xf", &archive, "-C"]).arg(out()));
    let emit = |arg: &str, lib: &str| match bin {
        Some(b) => println!("cargo:rustc-link-arg-bin={b}={arg}\ncargo:rustc-link-arg-tests={arg}"),
        None => println!("cargo:rustc-link-lib={lib}"),
    };
    if bin.is_some() {
        emit(&format!("{}/lib{name}.a", out().display()), "");
    } else {
        link_static(&name);
    }
    emit("-ldl", "dl");
    if os == "macos" {
        for fw in &["AppKit", "Foundation", "CoreFoundation"][usize::from(kind != "core")..] {
            emit(&format!("-Wl,-framework,{fw}"), &format!("framework={fw}"));
        }
        emit("-lbsm", "bsm");
        emit("-lresolv", "resolv");
    }
    true
}
pub fn archive(name: &str, compiler: &str, flags: &[&str], sources: &[PathBuf]) {
    let (dir, jobs, opt) = (
        out(),
        var("NUM_JOBS").parse().expect("jobs"),
        format!("-O{}", var("OPT_LEVEL")),
    );
    let lib = dir.join(format!("lib{name}.a"));
    let mut objects = Vec::with_capacity(sources.len());
    let cc = program(compiler, if compiler == "CC" { "cc" } else { "c++" });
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
        fs::remove_file(&lib).expect("remove");
    }
    run(Command::new(program("AR", "ar"))
        .arg("crs")
        .arg(lib)
        .args(objects));
    link_static(name);
}
