// SPDX-License-Identifier: MIT
fn main() {
    if cfg!(feature = "native-tests") {
        println!("cargo:rerun-if-env-changed=BPFTIME_TEST_RSP");
        if let Ok(rsp) = std::env::var("BPFTIME_TEST_RSP") {
            println!("cargo:rerun-if-changed={rsp}");
            println!("cargo:rustc-link-arg-tests=@{rsp}");
        }
    }
}
