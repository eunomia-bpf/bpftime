// SPDX-License-Identifier: MIT
//! Opaque VM handles. Callers own the handle until destruction,
//! serialize mutations and keep callback targets alive while in use.
#![no_std]
// The opaque handle contract applies to the complete native interface.
#![allow(clippy::missing_safety_doc)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

type Ptr = *mut c_void;
type Str = *const c_char;
macro_rules! return_if { ($c:expr $(, $v:expr)? $(,)?) => { if $c { return $($v)?; } }; }
macro_rules! some_or_return { ($v:expr $(, $m:expr)? $(,)?) => { match $v { Some(x) => x, None => return $($m)? } }; }
use core::cell::UnsafeCell;
use core::ffi::{c_char, c_void, CStr};
use core::mem::MaybeUninit;
use core::ptr::{null_mut, NonNull};
use core::sync::atomic::{AtomicBool, Ordering::*};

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

pub type AotEntry = unsafe extern "C" fn(Ptr, usize) -> u64;
pub type Unmap = unsafe fn(*mut u8, usize);
pub struct AotImage(pub u64, pub *mut u8, pub usize, pub Unmap);
#[allow(unsafe_code)]
impl Drop for AotImage {
    fn drop(&mut self) {
        unsafe { (self.3)(self.1, self.2) };
    }
}
use patch::Helpers;
pub use patch::{insn, Insn};
pub use ubpf::*;

type Backend = NonNull<c_void>;
type BoundsFn = Option<extern "C" fn(Ptr, u64, u64) -> bool>;
type Diagnostic = Option<NonNull<c_char>>;
// A C caller need not initialize the diagnostic slot before passing it in.
type ErrorOut<'a> = Option<&'a mut MaybeUninit<Diagnostic>>;
type Jit = Option<AotEntry>;
type Resolve<T = u32> = Option<extern "C" fn(T) -> u64>;

#[derive(Default)]
struct Lddw {
    fd: Resolve,
    idx: Resolve,
    val: Resolve<u64>,
    var: Resolve,
    code: Resolve,
}

fn check(valid: bool) -> Option<()> {
    valid.then_some(())
}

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
        check(!taken.load(Relaxed))?;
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
    image: Option<(AotImage, AotEntry)>,
    slot: Claim,
}

impl Vm {
    pub const NAME: &'static CStr = c"ubpf";

    /// Map-value loads resolve the descriptor or index before adding
    /// the signed offset from the second word of the instruction.
    pub fn set_lddw_helpers(
        &mut self,
        fd: Resolve,
        idx: Resolve,
        val: Resolve<u64>,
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

    #[allow(unsafe_code)]
    pub unsafe fn set_aot(&mut self, image: Option<(AotImage, AotEntry)>) {
        self.image = image;
    }

    pub fn helper_target(&self, id: Option<u32>) -> Option<(usize, usize)> {
        self.helpers.target(id)
    }

    // Slots are never reused. Replacing a helper invalidates its old slot.
    pub fn aot_signal_safe(&self, check: extern "C" fn(u32, *const c_void) -> bool) -> bool {
        self.image.as_ref().is_some_and(|(image, _)| {
            // The bit above the slots marks the map-value callback, unsafe in a signal handler.
            let slots = &self.helpers.slots;
            slots.iter().enumerate().all(|(i, &(id, addr))| {
                image.0 & (1 << i) == 0 || id.is_some_and(|n| check(n, addr as Ptr))
            }) && image.0 >> slots.len() == 0
        })
    }
}

#[cfg(all(test, feature = "native-tests"))]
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
            assert_eq!(unsafe { dup2(writer.as_raw_fd(), 2) }, 2);
            let outcome = std::panic::catch_unwind(|| {
                with_vm(|vm| {
                    assert_eq!(vm.load(&[insn(0x07, 0, 0, 1), jump, EXIT], None), 0);
                    assert_ne!(unsafe { ebpf_exec(vm, null_mut(), 0, &mut 0) }, 0);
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
