fn main() {
    println!("cargo:rustc-check-cfg=cfg(trap_fixture)");
    // Keep executable file offsets equal to offsets from the module base.
    if std::env::var("CARGO_CFG_TARGET_ARCH").expect("env") == "x86_64" {
        println!("cargo:rustc-link-arg=-Wl,-z,separate-code");
    }
    println!("cargo:rustc-check-cfg=cfg(trap_module)");
    println!("cargo:rerun-if-env-changed=BPFTIME_TRAP_MODULE");
    if let Ok(module) = std::env::var("BPFTIME_TRAP_MODULE") {
        println!("cargo:rustc-cfg=trap_module");
        println!("cargo:rerun-if-changed={module}");
        if let Some(sysroot) = option_env!("BPFTIME_TRAP_SYSROOT") {
            println!("cargo:rustc-link-arg-tests=--sysroot={sysroot}");
        }
        // Prefer the fixture's libc over the cross compiler's bundled copy.
        if let Some(libdir) = option_env!("BPFTIME_TRAP_LIBDIR") {
            println!("cargo:rustc-link-arg-tests=-L{libdir}");
        }
    }
}
