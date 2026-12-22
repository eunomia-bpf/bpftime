// SPDX-License-Identifier: MIT
#[path = "../../tools/build/frida.rs"]
mod frida;
#[path = "../../tools/build/output.rs"]
mod output;
fn main() {
    output::library("bpftime-agent-transformer");
    if std::env::var("CARGO_CFG_TARGET_ARCH").unwrap() != "riscv64" {
        frida::link("gum");
    }
}
