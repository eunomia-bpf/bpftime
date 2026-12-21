fn main() {
    let var = |name| std::env::var(name).unwrap();
    let apple = var("CARGO_CFG_TARGET_OS") == "macos";
    println!("cargo:rustc-check-cfg=cfg(ih_standalone)");
    let standalone = var("CARGO_PKG_NAME") == "inline-hook";
    let dir = if standalone { "src" } else { "../src" };
    let src = format!("{dir}/{}.S", var("CARGO_CFG_TARGET_ARCH"));
    let out = format!("{}/dispatch.s", var("OUT_DIR"));
    println!("cargo:rerun-if-changed={dir}");
    let flag = if apple { "-D__APPLE__" } else { "-U__APPLE__" };
    assert!(std::process::Command::new("cc").args(["-E", "-P", flag, &src, "-o", &out]).status().unwrap().success());
    if !standalone {
        return;
    }
    println!("cargo:rustc-cfg=ih_standalone");
    if apple {
        return;
    }
    let path = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("exports.map");
    // Use the bundled linker on both targets to combine the export maps.
    let sysroot =
        std::process::Command::new(std::env::var_os("RUSTC").unwrap()).args(["--print", "sysroot"]).output().unwrap();
    let root = String::from_utf8(sysroot.stdout).unwrap();
    let host = std::env::var("HOST").unwrap();
    println!("cargo:rustc-cdylib-link-arg=-B{}/lib/rustlib/{host}/bin/gcc-ld", root.trim());
    println!("cargo:rustc-cdylib-link-arg=-fuse-ld=lld");
    println!("cargo:rustc-cdylib-link-arg=-Wl,--no-undefined");
    println!("cargo:rustc-cdylib-link-arg=-Wl,--version-script={}", path.display());
    println!("cargo:rerun-if-changed=exports.map");
}
