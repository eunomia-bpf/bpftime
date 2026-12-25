// SPDX-License-Identifier: MIT
fn main() {
    if cfg!(feature = "native-tests") {
        println!("cargo:rerun-if-env-changed=BPFTIME_TEST_RSP");
        if let Ok(rsp) = std::env::var("BPFTIME_TEST_RSP") {
            println!("cargo:rerun-if-changed={rsp}");
            // The perf suite runs in the library test harness to access private sampler state.
            println!("cargo:rustc-link-arg=@{rsp}");
        }
    }
}
