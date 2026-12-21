// SPDX-License-Identifier: MIT
#[no_mangle]
#[inline(never)]
pub extern "C" fn compute(a: u64, b: u64) -> u64 {
    a * 3 + b
}
fn main() {
    println!("pid={}", std::process::id());
    println!("{}", compute as *const () as usize);
    loop {
        std::hint::black_box(compute(std::hint::black_box(100), 7));
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}
