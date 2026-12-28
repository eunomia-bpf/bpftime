// SPDX-License-Identifier: MIT
//! Opaque VM handles. Callers own the handle until destruction,
//! serialize mutations and keep callback targets alive while in use.
#![no_std]
// The opaque handle contract applies to the complete native interface.
#![allow(clippy::missing_safety_doc)]
#![deny(clippy::unwrap_used, clippy::expect_used, unsafe_code)]

#[cfg(any(feature = "std", panic = "unwind"))]
extern crate std;

mod patch;
mod ubpf;
pub use patch::{insn, Insn};
pub use ubpf::*;

#[cfg(all(test, feature = "native-tests"))]
fn with_vm(run: impl FnOnce(&mut Vm)) {
    let mut vm = VmHandle::create(Vm::NAME).unwrap_or_else(|| panic!("uBPF VM"));
    run(&mut vm);
}
#[cfg(all(test, feature = "native-tests"))]
#[allow(unsafe_code)]
mod tests {
    extern crate std;
    use super::ubpf::{free, load_bytes};
    use super::*;
    use core::{ffi::CStr, mem::MaybeUninit, ptr::null_mut, sync::atomic::*};
    use std::io::{self, Read};
    use std::os::fd::{AsFd, AsRawFd};
    use Ordering::*;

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
            assert_eq!(
                unsafe { vm.compile().map(|f| f(null_mut(), 0)) },
                Some(expected)
            );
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
            assert_eq!(unsafe { dup2(writer.as_raw_fd(), 2) }, 2);
            let outcome = std::panic::catch_unwind(|| {
                with_vm(|vm| {
                    assert_eq!(vm.load_insns(&[insn(0x07, 0, 0, 1), jump, EXIT]), 0);
                    assert!(vm.exec(&mut []).is_err());
                })
            });
            assert_eq!(unsafe { dup2(saved.as_raw_fd(), 2) }, 2);
            if let Err(err) = outcome {
                std::panic::resume_unwind(err)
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
            assert!(load_bytes(Some(vm), None, Some(&mut second)) < 0);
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
        static LOGGED: AtomicBool = AtomicBool::new(false);
        set_error_log(|m| {
            if !m.is_empty() {
                LOGGED.store(true, Relaxed)
            }
        });
        // r1 = 0x41414141; r0 = *(u64 *)r1; exit
        let oob = [
            super::insn(0xb7, 1, 0, 0x4141_4141),
            insn(0x79, 1, 0, 0),
            EXIT,
        ];
        with_vm(|vm| {
            assert_eq!((vm.load_insns(&oob), vm.exec(&mut []).is_err()), (0, true));
            assert!(LOGGED.load(Relaxed));
            if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
                // Safe exec must stay on the bounds-checked interpreter, never unchecked JIT.
                assert!(unsafe { vm.compile() }.is_some() && vm.exec(&mut []).is_err());
            }
        });
        set_error_log(|_| {});
    }
}
