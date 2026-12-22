// SPDX-License-Identifier: MIT
//! C ABI for opaque VM handles. Callers own the handle until destruction,
//! serialize mutations and keep callback targets alive while in use.
#![no_std]
#![allow(
    clippy::missing_safety_doc,
    reason = "The opaque handle contract applies to the complete native interface."
)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use core::cell::UnsafeCell;
use core::ffi::{c_char, c_void, CStr};
use core::mem::MaybeUninit;
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicBool, Ordering};

#[cfg(any(feature = "std", panic = "unwind"))]
extern crate std;
#[cfg(all(not(test), not(feature = "std"), panic = "abort"))]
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
// A C caller need not initialize the diagnostic slot before passing it in.
type ErrorOut<'a> = Option<&'a mut MaybeUninit<*mut c_char>>;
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
pub struct Vm {
    raw: Ptr,
    helpers: patch::Helpers,
    image: Option<(aot::Image, aot::Entry)>,
    slot: &'static Slot<Vm>,
}

// Only an explicit char ** request requires a caller-owned, freeable copy.
fn message(out: ErrorOut, reason: &CStr) {
    if let Some(out) = out {
        out.write(unsafe { strdup(reason.as_ptr()) });
    }
}

// The uBPF call must return only null or a malloc-owned diagnostic.
unsafe fn with_error<T>(out: ErrorOut, call: impl FnOnce(&mut *mut c_char) -> T) -> T {
    let mut err = null_mut();
    let result = call(&mut err);
    if !err.is_null() {
        match out {
            Some(out) => *out = MaybeUninit::new(err),
            None => free(err.cast()),
        }
    }
    result
}

#[no_mangle]
pub unsafe extern "C" fn ebpf_create(name: *const c_char) -> *mut Vm {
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

pub fn ebpf_get_vm_name(vm: Option<&Vm>) -> *const c_char {
    vm.map_or(null(), |_| c"ubpf".as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn ebpf_destroy(vm: *mut Vm) {
    let Some(v) = vm.as_mut() else { return };
    v.image = None;
    ubpf_destroy(v.raw);
    v.slot.release();
}

#[no_mangle]
pub unsafe extern "C" fn ebpf_register(
    vm: *mut Vm,
    id: u32,
    name: *const c_char,
    func: Ptr,
) -> i32 {
    let Some(v) = vm.as_mut() else { return -1 };
    if name.is_null() {
        return -1;
    }
    let Some((slot, target)) = v.helpers.register(id) else {
        return -1;
    };
    let rc = ubpf_register(v.raw, slot, name, func);
    if rc != 0 {
        return rc;
    }
    *target = func as usize;
    if CStr::from_ptr(name) == c"bpf_tail_call" {
        return ubpf_set_unwind_function_index(v.raw, slot);
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn ebpf_load(vm: *mut Vm, code: *const u8, len: u32, error: Error) -> i32 {
    let error = error.cast::<MaybeUninit<_>>().as_mut();
    let (rc, reason) = match (vm.as_ref(), program_len(len)) {
        (None, _) => (-1, c"VM instance is null"),
        _ if code.is_null() => (-1, c"Null bytecode"),
        (_, Err(err)) => err,
        (Some(v), Ok(n)) => return load(v, core::slice::from_raw_parts(code, n), error),
    };
    message(error, reason);
    rc
}

pub unsafe fn ebpf_unload_code(vm: *mut Vm) {
    let Some(v) = vm.as_mut() else { return };
    v.image = None;
    ubpf_unload_code(v.raw);
}

#[no_mangle]
pub unsafe extern "C" fn ebpf_exec(vm: *const Vm, mem: Ptr, len: usize, out: *mut u64) -> i32 {
    let Some(v) = vm.as_ref() else { return -1 };
    if out.is_null() {
        return -1;
    }
    if let Some((_, entry)) = &v.image {
        out.write(entry(mem, len));
        return 0;
    }
    ubpf_exec(v.raw, mem, len, out)
}

#[no_mangle]
pub unsafe extern "C" fn ebpf_compile(vm: *mut Vm, error: Error) -> Jit {
    let error = error.cast::<MaybeUninit<_>>().as_mut();
    let Some(v) = vm.as_ref() else {
        message(error, c"VM instance is null");
        return None;
    };
    with_error(error, |e| compile(v, e))
}

#[forbid(unsafe_code)]
pub fn ebpf_set_lddw_helpers(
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
pub unsafe extern "C" fn ebpf_load_aot_object(vm: *mut Vm, buf: *const u8, len: usize) -> Jit {
    let vm = vm.as_mut()?;
    vm.image = aot::load(buf, len, &vm.helpers);
    vm.image.as_ref().map(|(_, entry)| *entry)
}

// Slots are never reused. Replacing a helper invalidates its old slot.
#[forbid(unsafe_code)]
pub fn ebpf_aot_signal_safe(
    vm: Option<&Vm>,
    check: extern "C" fn(u32, *const c_void) -> bool,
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

#[no_mangle]
pub unsafe extern "C" fn ebpf_toggle_bounds_check(vm: *mut Vm, enable: bool) -> bool {
    vm.as_ref()
        .is_some_and(|v| ubpf_toggle_bounds_check(v.raw, enable))
}
pub unsafe fn ebpf_register_data_bounds_check(vm: *mut Vm, check: BoundsFn, ctx: Ptr) -> i32 {
    vm.as_ref()
        .map_or(-1, |v| ubpf_register_data_bounds_check(v.raw, ctx, check))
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

    fn with_vm(run: impl FnOnce(&mut Vm)) {
        unsafe {
            let vm = ebpf_create(c"ubpf".as_ptr());
            assert!(!vm.is_null());
            assert_eq!(CREATED.swap(0, Relaxed), 1);
            run(&mut *vm);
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

    fn load(vm: &mut Vm, code: &[[u8; 8]], error: Option<&mut *mut c_char>) -> i32 {
        let bytes = code.as_flattened();
        let out = error.map_or(null_mut(), core::ptr::from_mut);
        unsafe { ebpf_load(vm, bytes.as_ptr(), bytes.len() as u32, out) }
    }

    fn check_interpreter(vm: &mut Vm, code: &[[u8; 8]]) {
        assert_eq!(load(vm, code, Some(&mut null_mut())), 0);
        let mut result = 0;
        assert_eq!(unsafe { ebpf_exec(vm, null_mut(), 0, &mut result) }, 0);
        assert_eq!(result, 42);
    }

    fn check_jit(vm: &mut Vm, expected: u64) {
        if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            let result = unsafe { ebpf_compile(vm, null_mut()).map(|run| run(null_mut(), 0)) };
            assert_eq!(result, Some(expected));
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
            with_vm(|vm| {
                assert_eq!(load(vm, &code, None), 0);
                check_jit(vm, expected as u64);
            });
        }
    }

    #[test]
    fn lifetime() {
        with_vm(|_| {});
        with_vm(|vm| assert!(load(vm, &[insn(0xff, 0, 0, 0)], None) < 0));
        let loaded = |vm: &mut Vm| check_interpreter(vm, &[insn(0xb7, 0, 0, 42), EXIT]);
        with_vm(loaded);
        with_vm(|vm| {
            loaded(vm);
            unsafe { ebpf_unload_code(vm) };
        });
        with_vm(|vm| {
            loaded(vm);
            check_jit(vm, 42);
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
                        assert_eq!(load(vm, &[insn(0x07, 0, 0, 1), jump, EXIT], None), 0);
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

    fn register_helper(vm: &mut Vm, id: u32) {
        let rc = unsafe { ebpf_register(vm, id, c"helper".as_ptr(), helper as Ptr) };
        assert_eq!(rc, 0);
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
            with_vm(|vm| {
                if register {
                    register_helper(vm, 3);
                }
                check_interpreter(vm, &local);
                check_jit(vm, 42);
            });
        }
        for src in [1, 2] {
            with_vm(|vm| assert!(load(vm, &[call(src, 99), EXIT], None) < 0));
        }
    }

    #[test]
    fn retry_preserves_bytecode_and_diagnostics() {
        let (mut first, mut second) = (null_mut(), null_mut());
        with_vm(|vm| {
            let code = [insn(0x85, 0, 0, 64), EXIT];
            assert!(load(vm, &code, Some(&mut first)) < 0 && !first.is_null());
            assert!(unsafe { ebpf_load(vm, null(), 0, &mut second) } < 0 && !second.is_null());
            register_helper(vm, 64);
            assert_eq!(load(vm, &code, None), 0);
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
