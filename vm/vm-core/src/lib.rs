// SPDX-License-Identifier: MIT
//! Opaque VM handles. Callers own the handle until destruction,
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
use core::ptr::{null_mut, NonNull};
use core::sync::atomic::{AtomicBool, Ordering};

#[cfg(any(feature = "std", panic = "unwind"))]
extern crate std;
#[cfg(all(not(test), not(feature = "std"), panic = "abort"))]
#[panic_handler]
#[allow(unsafe_code)]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}

mod aot;
pub mod elf;
mod patch;
mod ubpf;
pub use patch::{insn, Insn};
use ubpf::*;

type Backend = NonNull<c_void>;
type Ptr = *mut c_void;
type Diagnostic = Option<NonNull<c_char>>;
// A C caller need not initialize the diagnostic slot before passing it in.
type ErrorOut<'a> = Option<&'a mut MaybeUninit<Diagnostic>>;
type Jit = Option<aot::Entry>;
type Resolve = Option<extern "C" fn(u32) -> u64>;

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
    fn strdup(s: *const c_char) -> Diagnostic;
}

// A slot stays reserved from before initialization until its last use.
// The C owner publishes the handle and serializes destruction with all users.
struct Slot<T> {
    taken: AtomicBool,
    storage: UnsafeCell<T>,
}

// SAFETY: Only the successful claimant accesses storage. Release after the
// last access pairs with the next claim, even when a backend fails to start.
#[allow(unsafe_code)]
unsafe impl<T> Sync for Slot<T> {}

impl<T> Slot<T> {
    const fn new(value: T) -> Self {
        Self {
            taken: AtomicBool::new(false),
            storage: UnsafeCell::new(value),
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
static VMS: [Slot<MaybeUninit<Vm>>; MAX_VMS] =
    [const { Slot::new(MaybeUninit::uninit()) }; MAX_VMS];

// Keep dispatch data together ahead of the cold helper table.
#[repr(C)]
pub struct Vm {
    raw: Backend,
    helpers: patch::Helpers,
    image: Option<(aot::Image, aot::Entry)>,
    slot: &'static Slot<MaybeUninit<Vm>>,
}

// Only an explicit char ** request requires a caller-owned, freeable copy.
#[allow(unsafe_code)]
fn message(out: ErrorOut, reason: &CStr) {
    if let Some(out) = out {
        out.write(unsafe { strdup(reason.as_ptr()) });
    }
}

// The uBPF call must return only null or a malloc-owned diagnostic.
#[allow(unsafe_code)]
unsafe fn with_error<T>(out: ErrorOut, call: impl FnOnce(&mut Diagnostic) -> T) -> T {
    let mut err = None;
    let result = call(&mut err);
    if let Some(reason) = err {
        match out {
            Some(out) => {
                out.write(err);
            }
            None => unsafe { free(reason.as_ptr().cast()) },
        }
    }
    result
}

#[no_mangle]
#[allow(unsafe_code)]
pub unsafe extern "C" fn ebpf_create(name: *const c_char) -> *mut Vm {
    if name.is_null() || unsafe { CStr::from_ptr(name) } != Vm::NAME {
        return null_mut();
    }
    let Some(slot) = Slot::claim(&VMS) else {
        return null_mut();
    };
    let Some(raw) = (unsafe { ubpf_create() }) else {
        slot.release();
        return null_mut();
    };
    unsafe { ubpf_set_error_print(raw, silent) };
    unsafe { ubpf_set_instruction_limit(raw, 1_000_000, None) };
    unsafe {
        (*slot.storage.get()).write(Vm {
            slot,
            raw,
            helpers: patch::Helpers::new(),
            image: None,
        })
    }
}

#[no_mangle]
#[allow(unsafe_code)]
pub unsafe extern "C" fn ebpf_destroy(vm: *mut Vm) {
    let Some(v) = (unsafe { vm.as_mut() }) else {
        return;
    };
    v.image = None;
    unsafe { ubpf_destroy(v.raw) };
    v.slot.release();
}

#[no_mangle]
#[allow(unsafe_code)]
pub unsafe extern "C" fn ebpf_load(vm: *mut Vm, code: *const u8, len: u32, error: ErrorOut) -> i32 {
    let (rc, reason) = match (unsafe { vm.as_mut() }, instruction_count(len)) {
        (None, _) => (-1, c"VM instance is null"),
        _ if code.is_null() => (-1, c"Null bytecode"),
        (_, Err(err)) => err,
        (Some(v), Ok(n)) => {
            return v.load(
                unsafe { core::slice::from_raw_parts(code.cast(), n) },
                error,
            )
        }
    };
    message(error, reason);
    rc
}

#[no_mangle]
#[allow(unsafe_code)]
pub unsafe extern "C" fn ebpf_exec(vm: *const Vm, mem: Ptr, len: usize, out: *mut u64) -> i32 {
    let (Some(v), Some(out)) = (unsafe { vm.as_ref() }, NonNull::new(out)) else {
        return -1;
    };
    if let Some((_, entry)) = &v.image {
        unsafe { out.write(entry(mem, len)) };
        return 0;
    }
    unsafe { ubpf_exec(v.raw, mem, len, out) }
}

impl Vm {
    pub const NAME: &'static CStr = c"ubpf";

    /// The backend retains the helper name and function until destruction.
    #[allow(unsafe_code)]
    pub unsafe fn register(&mut self, id: u32, name: &CStr, func: Ptr) -> i32 {
        let Some((slot, target)) = self.helpers.register(id) else {
            return -1;
        };
        let rc = unsafe { ubpf_register(self.raw, slot, NonNull::from(name).cast(), func) };
        if rc != 0 {
            return rc;
        }
        *target = func as usize;
        if name == c"bpf_tail_call" {
            return unsafe { ubpf_set_unwind_function_index(self.raw, slot) };
        }
        0
    }

    #[allow(unsafe_code)]
    pub fn unload(&mut self) {
        self.image = None;
        unsafe { ubpf_unload_code(self.raw) }
    }

    #[allow(unsafe_code)]
    pub fn set_data_bounds_check(&mut self, check: BoundsFn) -> i32 {
        unsafe { ubpf_register_data_bounds_check(self.raw, null_mut(), check) }
    }

    pub fn set_lddw_helpers(
        &mut self,
        fd: Resolve,
        idx: Resolve,
        val: Option<extern "C" fn(u64) -> u64>,
        var: Resolve,
        code: Resolve,
    ) {
        self.helpers.lddw = Lddw {
            fd,
            idx,
            val,
            var,
            code,
        };
    }

    // Slots are never reused. Replacing a helper invalidates its old slot.
    pub fn aot_signal_safe(&self, check: extern "C" fn(u32, *const c_void) -> bool) -> bool {
        let Some((image, _)) = &self.image else {
            return false;
        };
        let mut used = image.1;
        for (id, addr) in self.helpers.ids.iter().zip(&self.helpers.targets) {
            if used & 1 != 0 && !id.is_some_and(|n| check(n, *addr as Ptr)) {
                return false;
            }
            used >>= 1;
        }
        used == 0 // The map-value callback cannot run in a signal handler.
    }
}

type BoundsFn = Option<extern "C" fn(Ptr, u64, u64) -> bool>;

#[no_mangle]
#[allow(unsafe_code)]
pub extern "C" fn ebpf_toggle_bounds_check(vm: Option<&mut Vm>, enable: bool) -> bool {
    vm.is_some_and(|v| unsafe { ubpf_toggle_bounds_check(v.raw, enable) })
}

#[cfg(all(
    test,
    any(
        feature = "native-tests",
        all(target_os = "linux", target_arch = "x86_64")
    )
))]
#[allow(unsafe_code)]
fn with_vm(run: impl FnOnce(&mut Vm)) {
    unsafe {
        let Some(vm) = ebpf_create(c"ubpf".as_ptr()).as_mut() else {
            panic!("failed to create uBPF VM");
        };
        run(vm);
        ebpf_destroy(vm);
    }
}

#[cfg(all(test, feature = "native-tests"))]
#[allow(unsafe_code)]
mod tests {
    extern crate std;
    use super::*;
    use std::io::{self, Read};
    use std::os::fd::{AsFd, AsRawFd};

    extern "C" {
        fn dup2(old: i32, new: i32) -> i32;
    }

    const EXIT: [u8; 8] = [0x95, 0, 0, 0, 0, 0, 0, 0];
    fn insn(op: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
        let shift = if cfg!(target_endian = "little") { 4 } else { 0 };
        let mut bytes = [op, src << shift, 0, 0, 0, 0, 0, 0];
        bytes[2..4].copy_from_slice(&off.to_ne_bytes());
        bytes[4..].copy_from_slice(&imm.to_ne_bytes());
        bytes
    }

    fn check_interpreter(vm: &mut Vm, code: &[[u8; 8]]) {
        assert_eq!(vm.load(code, None), 0);
        let mut result = 0;
        assert_eq!(unsafe { ebpf_exec(vm, null_mut(), 0, &mut result) }, 0);
        assert_eq!(result, 42);
    }

    fn check_jit(vm: &mut Vm, expected: u64) {
        if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            let result = unsafe { vm.compile().map(|run| run(null_mut(), 0)) };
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
                assert_eq!(vm.load(&code, None), 0);
                check_jit(vm, expected as u64);
            });
        }
    }

    #[test]
    fn lifetime() {
        with_vm(|_| {});
        with_vm(|vm| assert!(vm.load(&[insn(0xff, 0, 0, 0)], None) < 0));
        let loaded = |vm: &mut Vm| check_interpreter(vm, &[insn(0xb7, 0, 0, 42), EXIT]);
        with_vm(loaded);
        with_vm(|vm| {
            loaded(vm);
            vm.unload();
            loaded(vm);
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
                        assert_eq!(vm.load(&[insn(0x07, 0, 0, 1), jump, EXIT], None), 0);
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
        let rc = unsafe { vm.register(id, c"helper", helper as Ptr) };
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
            with_vm(|vm| assert!(vm.load(&[call(src, 99), EXIT], None) < 0));
        }
    }

    #[test]
    fn retry_preserves_bytecode_and_diagnostics() {
        let [mut first, mut second] = [MaybeUninit::new(None); 2];
        with_vm(|vm| {
            let code = [insn(0x85, 0, 0, 64), EXIT];
            assert!(vm.load(&code, Some(&mut first)) < 0);
            assert!(unsafe { ebpf_load(vm, core::ptr::null(), 0, Some(&mut second)) } < 0);
            register_helper(vm, 64);
            assert_eq!(vm.load(&code, None), 0);
            assert_eq!(code[0], insn(0x85, 0, 0, 64));
        });
        unsafe {
            let (Some(first), Some(second)) = (first.assume_init(), second.assume_init()) else {
                panic!()
            };
            assert_eq!(
                CStr::from_ptr(first.as_ptr()),
                c"call to nonexistent function 64 at PC 0"
            );
            assert_eq!(CStr::from_ptr(second.as_ptr()), c"Null bytecode");
            free(first.as_ptr().cast());
            free(second.as_ptr().cast());
        }
    }
}
