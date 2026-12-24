use std::process::Command;

fn main() {
    let var = |name| std::env::var(name).unwrap();
    let apple = var("CARGO_CFG_TARGET_OS") == "macos";
    println!("cargo:rustc-check-cfg=cfg(ih_standalone)");
    let standalone = var("CARGO_PKG_NAME") == "inline-hook";
    let dir = if standalone { "../../src" } else { "src" };
    let src = format!("{dir}/{}.S", var("CARGO_CFG_TARGET_ARCH"));
    let out = format!("{}/dispatch.s", var("OUT_DIR"));
    println!("cargo:rerun-if-changed={dir}");
    let flag = if apple { "-D__APPLE__" } else { "-U__APPLE__" };
    assert!(Command::new("cc")
        .args(["-E", "-P", flag, &src, "-o", &out])
        .status()
        .unwrap()
        .success());
    if !standalone {
        return;
    }
    println!("cargo:rustc-cfg=ih_standalone");
    if apple {
        return;
    }
    let manifest = var("CARGO_MANIFEST_DIR");
    // Use the bundled linker on both targets to combine the export maps.
    let mut rustc = Command::new(std::env::var_os("RUSTC").unwrap());
    let sysroot = rustc.args(["--print", "sysroot"]).output().unwrap();
    let root = String::from_utf8(sysroot.stdout).unwrap();
    let root = root.trim();
    let host = var("HOST");
    println!("cargo:rustc-cdylib-link-arg=-B{root}/lib/rustlib/{host}/bin/gcc-ld");
    println!("cargo:rustc-cdylib-link-arg=-fuse-ld=lld");
    println!("cargo:rustc-cdylib-link-arg=-Wl,--no-undefined");
    println!("cargo:rustc-cdylib-link-arg=-Wl,--version-script={manifest}/exports.map");
    println!("cargo:rerun-if-changed=exports.map");
}
