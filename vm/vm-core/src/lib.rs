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
type Jit = Option<unsafe extern "C" fn(Ptr, usize) -> u64>;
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
unsafe extern "C" fn ebpf_get_vm_name(vm: *const Vm) -> *const c_char {
    vm.as_ref().map_or(null(), |_| c"ubpf".as_ptr())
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
    register(v.raw, &mut v.helpers, id, name, func)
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
unsafe extern "C" fn ebpf_set_lddw_helpers(
    vm: *mut Vm,
    fd: Resolve,
    idx: Resolve,
    val: Option<extern "C" fn(u64) -> u64>,
    var: Resolve,
    code: Resolve,
) {
    let Some(v) = vm.as_mut() else { return };
    let lddw = Lddw {
        fd,
        idx,
        val,
        var,
        code,
    };
    v.helpers.lddw = lddw;
}

#[no_mangle]
unsafe extern "C" fn ebpf_load_aot_object(vm: *mut Vm, buf: *const u8, len: usize) -> Jit {
    let vm = vm.as_mut()?;
    vm.image = aot::load(buf, len, &vm.helpers);
    vm.image.as_ref().map(|(_, entry)| *entry)
}

// Slots are never reused. Replacing a helper invalidates its old slot.
#[no_mangle]
unsafe extern "C" fn ebpf_aot_signal_safe(
    vm: *const Vm,
    check: extern "C" fn(u32, Ptr) -> bool,
) -> bool {
    let Some(v) = vm.as_ref() else { return false };
    let Some((image, _)) = &v.image else {
        return false;
    };
    let mut used = image.2;
    for (id, addr) in v.helpers.ids.iter().zip(v.helpers.targets.iter()) {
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
    ($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty, $fallback:expr, $call:ident($($pass:ident),*)) => {
        #[no_mangle]
        unsafe extern "C" fn $name(vm: *mut Vm, $($arg: $ty),*) -> $ret {
            if let Some(Vm { raw, .. }) = vm.as_ref() {
                return $call(*raw, $($pass),*);
            }
            $fallback
        }
    }
}
ubpf_only!(
    ebpf_toggle_bounds_check(enable: bool) -> bool,
    false,
    ubpf_toggle_bounds_check(enable)
);
ubpf_only!(
    ebpf_set_error_print(print: PrintFn) -> (),
    (),
    ubpf_set_error_print(print)
);
ubpf_only!(
    ebpf_register_data_bounds_check(check: BoundsFn, ctx: Ptr) -> i32,
    -1,
    ubpf_register_data_bounds_check(ctx, check)
);
ubpf_only!(
    ebpf_set_unwind_function_index(idx: u32) -> i32,
    -1,
    ubpf_set_unwind_function_index(idx)
);
ubpf_only!(
    ebpf_set_pointer_secret(secret: u64) -> i32,
    -1,
    ubpf_set_pointer_secret(secret)
);
