fn main() {
    let path = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
        .join("exports.map");
    println!("cargo:rustc-cdylib-link-arg=-Wl,--no-undefined");
    // GNU ld rejects combining its generated anonymous script with another.
    // On that linker rustc's export script and assembly hidden visibility apply.
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
            path.display()
        );
    }
    println!("cargo:rerun-if-changed=exports.map");
}
