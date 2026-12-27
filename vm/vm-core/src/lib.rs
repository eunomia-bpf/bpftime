// SPDX-License-Identifier: MIT
//! Opaque VM handles. Callers own the handle until destruction,
//! serialize mutations and keep callback targets alive while in use.
#![no_std]
// The opaque handle contract applies to the complete native interface.
#![allow(clippy::missing_safety_doc)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use core::cell::UnsafeCell;
use core::ffi::{c_char, c_void, CStr};
use core::mem::MaybeUninit;
use core::ptr::{null_mut, NonNull};
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering::*};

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

mod patch;
mod ubpf;

use patch::Helpers;
pub use patch::{insn, Insn};
pub use ubpf::*;

type Ptr = *mut c_void;
type Str = *const c_char;
type Backend = NonNull<c_void>;
type BoundsFn = Option<extern "C" fn(Ptr, u64, u64) -> bool>;
// A C caller need not initialize the diagnostic slot before passing it in.
type ErrorOut<'a> = Option<&'a mut MaybeUninit<Option<NonNull<c_char>>>>;
pub type Entry = unsafe extern "C" fn(Ptr, usize) -> u64;
type Resolve<T = u32> = Option<extern "C" fn(T) -> u64>;

pub type Helper = extern "C" fn(u64, u64, u64, u64, u64) -> u64;
pub type Lddw = (Resolve, Resolve, Resolve<u64>, Resolve, Resolve);

// A slot stays reserved from before initialization until its last use.
// The C owner publishes the handle and serializes destruction with all users.
struct Slot<T>(AtomicBool, UnsafeCell<T>);

// SAFETY: Only the successful claimant accesses storage. Release after the
// last access pairs with the next claim, even when a backend fails to start.
#[allow(unsafe_code)]
unsafe impl<T> Sync for Slot<T> {}

const fn slot<T>(value: T) -> Slot<T> {
    Slot(AtomicBool::new(false), UnsafeCell::new(value))
}

// Skip busy slots with a relaxed read. Only the successful exchange
// needs to acquire the previous owner's writes.
fn claim<T>(pool: &'static [Slot<T>]) -> Option<(Claim, NonNull<T>)> {
    pool.iter().find_map(|Slot(taken, storage)| {
        (!taken.load(Relaxed)).then_some(())?;
        taken.compare_exchange(false, true, Acquire, Relaxed).ok()?;
        Some((Claim(taken), NonNull::new(storage.get())?))
    })
}

struct Claim(&'static AtomicBool);

impl Drop for Claim {
    fn drop(&mut self) {
        self.0.store(false, Release);
    }
}

static VMS: [Slot<MaybeUninit<Vm>>; 1024] = [const { slot(MaybeUninit::uninit()) }; 1024];

// uBPF rejects counts >= UBPF_MAX_INSTS. Keep large copies off the host stack.
const MAX_INSNS: usize = 65_535;
const EMPTY: Insn = insn(0, 0, 0, 0);
static LARGE: [Slot<[Insn; MAX_INSNS]>; 4] = [const { slot([EMPTY; MAX_INSNS]) }; 4];

// Keep dispatch data together ahead of the cold helper table.
#[repr(C)]
pub struct Vm {
    raw: Backend,
    helpers: Helpers,
    slot: Claim,
}

#[cfg(all(test, feature = "native-tests"))]
fn with_vm(run: impl FnOnce(&mut Vm)) {
    let Some(mut vm) = VmHandle::create(Vm::NAME) else {
        panic!("failed to create uBPF VM");
    };
    run(&mut vm);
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

    const EXIT: Insn = super::insn(0x95, 0, 0, 0);
    fn insn(op: u8, src: u8, off: i16, imm: i32) -> Insn {
        let shift = if cfg!(target_endian = "little") { 4 } else { 0 };
        super::insn(op, src << shift, off, imm)
    }

    fn check_interpreter(vm: &mut Vm, code: &[Insn]) {
        assert_eq!(vm.load_insns(code), 0);
        assert_eq!(vm.exec(&mut []), Ok(42));
    }

    fn check_jit(vm: &mut Vm, expected: u64) {
        if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            let Some(entry) = (unsafe { vm.compile() }) else {
                panic!("JIT compilation failed");
            };
            assert_eq!(unsafe { entry(null_mut(), 0) }, expected);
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
                assert_eq!(vm.load_insns(&code), 0);
                check_jit(vm, expected as u64);
            });
        }
    }

    #[test]
    fn lifetime() {
        with_vm(|_| {});
        with_vm(|vm| assert!(vm.load_insns(&[insn(0xff, 0, 0, 0)]) < 0));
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
                        assert_eq!(vm.load_insns(&[insn(0x07, 0, 0, 1), jump, EXIT]), 0);
                        assert!(vm.exec(&mut []).is_err());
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
        assert_eq!(vm.register(id, c"helper", helper), 0);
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
            with_vm(|vm| assert!(vm.load_insns(&[call(src, 99), EXIT]) < 0));
        }
    }

    #[test]
    fn retry_preserves_bytecode_and_diagnostics() {
        let [mut first, mut second] = [MaybeUninit::new(None); 2];
        with_vm(|vm| {
            let code = [insn(0x85, 0, 0, 64), EXIT];
            assert!(vm.load(code.iter().copied(), Some(&mut first)) < 0);
            assert!(unsafe { ebpf_load(vm, core::ptr::null(), 0, Some(&mut second)) } < 0);
            register_helper(vm, 64);
            assert_eq!(vm.load_insns(&code), 0);
            assert_eq!(code[0].imm, 64);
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

    #[test]
    fn safe_exec_enforces_bounds_even_after_jit_compile() {
        use core::sync::atomic::AtomicUsize;
        static LOGGED: AtomicUsize = AtomicUsize::new(0);
        set_error_log(|msg| {
            if !msg.is_empty() {
                LOGGED.fetch_add(1, Relaxed);
            }
        });
        // r1 = 0x41414141; r0 = *(u64 *)r1; exit
        let mut oob = [insn(0xb7, 0, 0, 0x4141_4141), insn(0x79, 1, 0, 0), EXIT];
        oob[0].regs = 1;
        with_vm(|vm| {
            assert_eq!(vm.load_insns(&oob), 0);
            assert!(vm.exec(&mut []).is_err());
            assert!(LOGGED.load(Relaxed) > 0);
            if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
                assert!(unsafe { vm.compile() }.is_some());
                // Safe exec must stay on the bounds-checked interpreter, never unchecked JIT.
                assert!(vm.exec(&mut []).is_err());
            }
        });
        set_error_log(|_| {});
    }
}
