fn main() {
    let path = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
        .join("exports.map");
    // Use the bundled linker on both targets to combine the export maps.
    let sysroot = std::process::Command::new(std::env::var_os("RUSTC").unwrap())
        .args(["--print", "sysroot"])
        .output()
        .unwrap();
    let root = String::from_utf8(sysroot.stdout).unwrap();
    let host = std::env::var("HOST").unwrap();
    println!(
        "cargo:rustc-cdylib-link-arg=-B{}/lib/rustlib/{host}/bin/gcc-ld",
        root.trim()
    );
    println!("cargo:rustc-cdylib-link-arg=-fuse-ld=lld");
    println!("cargo:rustc-cdylib-link-arg=-Wl,--no-undefined");
    println!(
        "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
        path.display()
    );
    println!("cargo:rerun-if-changed=exports.map");
}
