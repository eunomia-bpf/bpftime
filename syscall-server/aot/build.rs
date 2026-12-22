// SPDX-License-Identifier: MIT
#[path = "../../tools/build/output.rs"]
mod output;

fn main() {
    output::library("bpftime-syscall-backends");
}
