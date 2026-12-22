// SPDX-License-Identifier: MIT
#[path = "../../tools/build/cuda.rs"]
mod cuda;
fn main() {
    cuda::link();
}
