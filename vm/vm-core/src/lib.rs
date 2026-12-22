// SPDX-License-Identifier: MIT
//! C ABI for opaque VM handles. Callers own the handle until destruction,
//! serialize mutations and keep callback targets alive while in use.
#![no_std]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use core::cell::UnsafeCell;
use core::ffi::{c_char, c_void, CStr};
use core::mem::MaybeUninit;
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicBool, Ordering};

#[cfg(not(test))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}

mod aot;
mod elf;
mod patch;
mod ubpf;
use ubpf::*;

type Ptr = *mut c_void;
type Error = *mut *mut c_char;
type Jit = Option<aot::Entry>;
type Resolve = Option<extern "C" fn(u32) -> u64>;

#[repr(C)]
#[derive(Default)]
struct Lddw {
    fd: Resolve,
    idx: Resolve,
    val: Option<extern "C" fn(u64) -> u64>,
    var: Resolve,
    code: Resolve,
}

extern "C" {
    fn free(p: Ptr);
    fn strdup(s: *const c_char) -> *mut c_char;
}

// A slot stays reserved from before initialization until its last use.
// The C owner publishes the handle and serializes destruction with all users.
struct Slot<T> {
    taken: AtomicBool,
    storage: UnsafeCell<MaybeUninit<T>>,
}

// SAFETY: Only the successful claimant accesses storage. Release after the
// last access pairs with the next claim, even when a backend fails to start.
unsafe impl<T> Sync for Slot<T> {}

impl<T> Slot<T> {
    const fn empty() -> Self {
        Self {
            taken: AtomicBool::new(false),
            storage: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    fn claim(pool: &[Self]) -> Option<&Self> {
        pool.iter().find(|s| {
            !s.taken.load(Ordering::Relaxed)
                && s.taken
                    .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
        })
    }

    fn release(&self) {
        self.taken.store(false, Ordering::Release);
    }
}

const MAX_VMS: usize = 1024;
static VMS: [Slot<Vm>; MAX_VMS] = [const { Slot::empty() }; MAX_VMS];

// Keep dispatch data together ahead of the cold helper table.
#[repr(C)]
struct Vm {
    raw: Ptr,
    helpers: patch::Helpers,
    image: Option<(aot::Image, aot::Entry)>,
    slot: &'static Slot<Vm>,
}

// Only an explicit char ** request requires a caller-owned, freeable copy.
unsafe fn message(out: Error, reason: &CStr) {
    if !out.is_null() {
        *out = strdup(reason.as_ptr());
    }
}

// uBPF returns malloc-owned diagnostics. Transfer only on failure.
unsafe fn with_error<T>(out: Error, call: impl FnOnce(&mut *mut c_char) -> T) -> T {
    let mut err = null_mut::<c_char>();
    let result = call(&mut err);
    if !err.is_null() {
        if out.is_null() {
            free(err.cast())
        } else {
            *out = err
        }
    }
    result
}

#[no_mangle]
unsafe extern "C" fn ebpf_create(name: *const c_char) -> *mut Vm {
    if name.is_null() || CStr::from_ptr(name) != c"ubpf" {
        return null_mut();
    }
    let Some(slot) = Slot::claim(&VMS) else {
        return null_mut();
    };
    let raw = create_ubpf_vm_instance();
    if raw.is_null() {
        slot.release();
        return null_mut();
    }
    let vm = slot.storage.get().cast::<Vm>();
    vm.write(Vm {
        slot,
        raw,
        helpers: patch::Helpers::new(),
        image: None,
    });
    vm
}

#[no_mangle]
extern "C" fn ebpf_get_vm_name(vm: Option<&Vm>) -> *const c_char {
    vm.map_or(null(), |_| c"ubpf".as_ptr())
}

#[no_mangle]
unsafe extern "C" fn ebpf_destroy(vm: *mut Vm) {
    let Some(v) = vm.as_mut() else { return };
    v.image = None;
    ubpf_destroy(v.raw);
    v.slot.release();
}

#[no_mangle]
unsafe extern "C" fn ebpf_register(vm: *mut Vm, id: u32, name: *const c_char, func: Ptr) -> i32 {
    let Some(v) = vm.as_mut() else { return -1 };
    if name.is_null() {
        return -1;
    }
    let Some(slot) = v.helpers.register(id) else {
        return -1;
    };
    let rc = ubpf_register(v.raw, slot, name, func);
    if rc != 0 {
        return rc;
    }
    if let Some(target) = v.helpers.targets.get_mut(slot as usize - 1) {
        *target = func as usize;
    }
    if CStr::from_ptr(name) == c"bpf_tail_call" {
        return ubpf_set_unwind_function_index(v.raw, slot);
    }
    0
}

#[no_mangle]
unsafe extern "C" fn ebpf_load(vm: *mut Vm, code: *const u8, len: u32, error: Error) -> i32 {
    let Some(v) = vm.as_ref() else {
        message(error, c"VM instance is null");
        return -1;
    };
    if code.is_null() {
        message(error, c"Null bytecode");
        return -1;
    }
    load(v.raw, &v.helpers, code, len, error)
}

#[no_mangle]
unsafe extern "C" fn ebpf_unload_code(vm: *mut Vm) {
    let Some(v) = vm.as_mut() else { return };
    v.image = None;
    ubpf_unload_code(v.raw);
}

#[no_mangle]
unsafe extern "C" fn ebpf_exec(vm: *const Vm, mem: Ptr, len: usize, out: *mut u64) -> i32 {
    let Some(v) = vm.as_ref() else { return -1 };
    if out.is_null() {
        return -1;
    }
    if let Some((_, entry)) = &v.image {
        *out = entry(mem, len);
        return 0;
    }
    ubpf_exec(v.raw, mem, len, out)
}

#[no_mangle]
unsafe extern "C" fn ebpf_compile(vm: *mut Vm, error: Error) -> Jit {
    let Some(v) = vm.as_ref() else {
        message(error, c"VM instance is null");
        return None;
    };
    with_error(error, |e| compile(v.raw, e))
}

#[no_mangle]
extern "C" fn ebpf_set_lddw_helpers(
    vm: Option<&mut Vm>,
    fd: Resolve,
    idx: Resolve,
    val: Option<extern "C" fn(u64) -> u64>,
    var: Resolve,
    code: Resolve,
) {
    let Some(v) = vm else { return };
    v.helpers.lddw = Lddw {
        fd,
        idx,
        val,
        var,
        code,
    };
}

#[no_mangle]
unsafe extern "C" fn ebpf_load_aot_object(vm: *mut Vm, buf: *const u8, len: usize) -> Jit {
    let vm = vm.as_mut()?;
    vm.image = aot::load(buf, len, &vm.helpers);
    vm.image.as_ref().map(|(_, entry)| *entry)
}

// Slots are never reused. Replacing a helper invalidates its old slot.
#[no_mangle]
extern "C" fn ebpf_aot_signal_safe(
    vm: Option<&Vm>,
    check: extern "C" fn(u32, Ptr) -> bool,
) -> bool {
    let Some(v) = vm else { return false };
    let Some((image, _)) = &v.image else {
        return false;
    };
    let mut used = image.2;
    for (id, addr) in v.helpers.ids.iter().zip(&v.helpers.targets) {
        if used & 1 != 0 && !id.is_some_and(|n| check(n, *addr as Ptr)) {
            return false;
        }
        used >>= 1;
    }
    used == 0 // The map-value callback cannot run in a signal handler.
}

type PrintFn = Option<unsafe extern "C" fn(Ptr, *const c_char, ...) -> i32>;
type BoundsFn = Option<unsafe extern "C" fn(Ptr, u64, u64) -> bool>;

macro_rules! ubpf_only {
    ($(
        $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty, $fallback:expr, $call:ident($($pass:ident),*);
    )*) => {
        $(
            #[no_mangle]
            unsafe extern "C" fn $name(vm: *mut Vm, $($arg: $ty),*) -> $ret {
                vm.as_ref().map_or($fallback, |v| $call(v.raw, $($pass),*))
            }
        )*
    };
}
ubpf_only! {
    ebpf_toggle_bounds_check(enable: bool) -> bool, false, ubpf_toggle_bounds_check(enable);
    ebpf_set_error_print(print: PrintFn) -> (), (), ubpf_set_error_print(print);
    ebpf_register_data_bounds_check(check: BoundsFn, ctx: Ptr) -> i32, -1,
        ubpf_register_data_bounds_check(ctx, check);
    ebpf_set_unwind_function_index(idx: u32) -> i32, -1, ubpf_set_unwind_function_index(idx);
    ebpf_set_pointer_secret(secret: u64) -> i32, -1, ubpf_set_pointer_secret(secret);
}

#[cfg(all(test, feature = "native-tests"))]
mod tests {
    extern crate std;
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    use std::io::{self, Read};
    use std::os::fd::{AsFd, AsRawFd};

    static CREATED: AtomicUsize = AtomicUsize::new(0);
    static DESTROYED: AtomicUsize = AtomicUsize::new(0);

    extern "C" {
        fn __real_ubpf_create() -> Ptr;
        fn __real_ubpf_destroy(vm: Ptr);
        fn dup2(old: i32, new: i32) -> i32;
    }

    #[no_mangle]
    unsafe extern "C" fn __wrap_ubpf_create() -> Ptr {
        let vm = __real_ubpf_create();
        if !vm.is_null() {
            CREATED.fetch_add(1, Relaxed);
        }
        vm
    }

    #[no_mangle]
    unsafe extern "C" fn __wrap_ubpf_destroy(vm: Ptr) {
        DESTROYED.fetch_add(1, Relaxed);
        __real_ubpf_destroy(vm);
    }

    fn with_vm(run: impl FnOnce(*mut Vm)) {
        unsafe {
            let vm = ebpf_create(c"ubpf".as_ptr());
            assert!(!vm.is_null());
            assert_eq!(CREATED.swap(0, Relaxed), 1);
            run(vm);
            ebpf_destroy(vm);
            assert_eq!(DESTROYED.swap(0, Relaxed), 1);
        }
    }

    const EXIT: [u8; 8] = [0x95, 0, 0, 0, 0, 0, 0, 0];
    fn insn(op: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
        let shift = if cfg!(target_endian = "little") { 4 } else { 0 };
        let mut bytes = [op, src << shift, 0, 0, 0, 0, 0, 0];
        bytes[2..4].copy_from_slice(&off.to_ne_bytes());
        bytes[4..].copy_from_slice(&imm.to_ne_bytes());
        bytes
    }

    unsafe fn load(vm: *mut Vm, code: &[[u8; 8]], err: Error) -> i32 {
        ebpf_load(vm, code.as_ptr().cast(), size_of_val(code) as u32, err)
    }

    unsafe fn check_interpreter(vm: *mut Vm) {
        let mut result = 0;
        assert_eq!(ebpf_exec(vm, null_mut(), 0, &mut result), 0);
        assert_eq!(result, 42);
    }

    unsafe fn check_jit(vm: *mut Vm, expected: u64, error: Error) {
        if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            let jit = ebpf_compile(vm, error);
            assert_eq!(jit.map(|run| run(null_mut(), 0)), Some(expected));
        }
    }

    #[test]
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn jit_buffer() {
        // One MOV fits the default 64 KiB image. 16,000 force it to grow.
        for range in [7..8, 0..16_000] {
            let expected = range.end - 1;
            let mut code: std::vec::Vec<_> = range.map(|n| insn(0xb7, 0, 0, n)).collect();
            code.push(EXIT);
            with_vm(|vm| unsafe {
                assert_eq!(load(vm, &code, null_mut()), 0);
                check_jit(vm, expected as u64, null_mut());
            });
        }
    }

    #[test]
    fn lifetime() {
        with_vm(|_| {});
        with_vm(|vm| unsafe {
            let mut error = null_mut();
            assert!(load(vm, &[insn(0xff, 0, 0, 0)], &mut error) < 0);
            free(error.cast());
        });
        let loaded = |vm| unsafe {
            let mut error = null_mut();
            assert_eq!(load(vm, &[insn(0xb7, 0, 0, 42), EXIT], &mut error), 0);
            check_interpreter(vm);
        };
        with_vm(loaded);
        with_vm(|vm| unsafe {
            loaded(vm);
            ebpf_unload_code(vm);
        });
        with_vm(|vm| unsafe {
            loaded(vm);
            check_jit(vm, 42, &mut null_mut());
        });
    }

    #[test]
    fn instruction_limit_is_silent() -> io::Result<()> {
        // JA jumps by offset, JA32 by immediate.
        for jump in [insn(0x05, 0, -2, 0), insn(0x06, 0, 0, -2)] {
            let (mut reader, writer) = io::pipe()?;
            let saved = io::stderr().as_fd().try_clone_to_owned()?;
            unsafe {
                assert_eq!(dup2(writer.as_raw_fd(), 2), 2);
                let outcome = std::panic::catch_unwind(|| {
                    with_vm(|vm| {
                        assert_eq!(load(vm, &[insn(0x07, 0, 0, 1), jump, EXIT], null_mut()), 0);
                        assert_ne!(ebpf_exec(vm, null_mut(), 0, &mut 0), 0);
                    })
                });
                assert_eq!(dup2(saved.as_raw_fd(), 2), 2);
                if let Err(err) = outcome {
                    std::panic::resume_unwind(err)
                }
            }
            drop(writer);
            assert_eq!(reader.read(&mut [0])?, 0);
        }
        Ok(())
    }

    extern "C" fn helper(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
        99
    }

    unsafe fn register_helper(vm: *mut Vm, id: u32) {
        assert_eq!(ebpf_register(vm, id, c"helper".as_ptr(), helper as Ptr), 0);
    }

    #[test]
    fn local_calls() {
        let call = |src, imm| insn(0x85, src, 0, imm);
        // PC 0 -> 4 -> 2, even when helper 3 overlaps the first offset.
        let local = [
            call(1, 3),
            EXIT,
            insn(0xb7, 0, 0, 40),
            EXIT,
            call(1, -3),
            insn(0x07, 0, 0, 2),
            EXIT,
        ];
        for register in [false, true] {
            with_vm(|vm| unsafe {
                if register {
                    register_helper(vm, 3);
                }
                assert_eq!(load(vm, &local, null_mut()), 0);
                check_interpreter(vm);
                check_jit(vm, 42, null_mut());
            });
        }
        for src in [1, 2] {
            with_vm(|vm| unsafe {
                assert!(load(vm, &[call(src, 99), EXIT], null_mut()) < 0);
            });
        }
    }

    #[test]
    fn retry_preserves_bytecode_and_diagnostics() {
        let (mut first, mut second) = (null_mut(), null_mut());
        with_vm(|vm| unsafe {
            let mut code = [insn(0x85, 0, 0, 64), EXIT];
            let bytes = code.as_mut_ptr().cast();
            let len = size_of_val(&code) as u32;
            assert!(ebpf_load(vm, bytes, len, &mut first) < 0 && !first.is_null());
            assert!(ebpf_load(vm, null(), 0, &mut second) < 0 && !second.is_null());
            register_helper(vm, 64);
            assert_eq!(ebpf_load(vm, bytes, len, null_mut()), 0);
            assert_eq!(code[0], insn(0x85, 0, 0, 64));
        });
        unsafe {
            assert_eq!(
                CStr::from_ptr(first),
                c"call to nonexistent function 64 at PC 0"
            );
            assert_eq!(CStr::from_ptr(second), c"Null bytecode");
            free(first.cast());
            free(second.cast());
        }
    }
}
