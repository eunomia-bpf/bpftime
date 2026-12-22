// SPDX-License-Identifier: MIT
// Reuse the runtime's repr(C) records without linking a second runtime.
use std::env;

fn main() {
    if env::var_os("CARGO_FEATURE_NATIVE_TESTS").is_some() {
        println!("cargo:rerun-if-env-changed=BPFTIME_TEST_RSP");
        if let Ok(rsp) = env::var("BPFTIME_TEST_RSP") {
            println!("cargo:rerun-if-changed={rsp}");
            println!("cargo:rustc-link-arg-tests=@{rsp}");
        }
    }
}
