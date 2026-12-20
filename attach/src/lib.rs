#![no_std]
mod proc_maps; mod syscall_parse; mod uprobe_elf; mod ffi;
#[cfg(test)] extern crate std;
#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    extern "C" { fn __bpftime_attach_panic_forbidden() -> !; }
    unsafe { __bpftime_attach_panic_forbidden() }
}
