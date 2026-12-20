#![no_std]
#[rustfmt::skip]
mod proc_maps;
#[rustfmt::skip]
mod syscall_parse;
#[rustfmt::skip]
mod uprobe_elf;
#[rustfmt::skip]
mod ffi;
#[cfg(test)]
extern crate std;
#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_attach_panic_forbidden() -> !;
    }
    unsafe { __bpftime_attach_panic_forbidden() }
}
