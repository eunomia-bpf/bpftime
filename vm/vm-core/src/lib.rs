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

#[cfg(feature = "ubpf")]
mod patch;
#[cfg(feature = "ubpf")]
mod ubpf;
#[cfg(feature = "ubpf")]
use ubpf::*;

type Ptr = *mut c_void;
type Error = *mut *mut c_char;
type Jit = Option<unsafe extern "C" fn(Ptr, usize) -> u64>;
#[cfg(feature = "llvm")]
type Exec = unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32;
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

#[cfg(feature = "llvm")]
#[repr(C)]
struct Llvm {
    create: unsafe extern "C" fn() -> Ptr,
    destroy: unsafe extern "C" fn(Ptr),
    register: unsafe extern "C" fn(Ptr, u32, *const c_char, Ptr) -> i32,
    load: unsafe extern "C" fn(Ptr, *const u8, u32, Error) -> i32,
    unload: unsafe extern "C" fn(Ptr),
    exec: Exec,
    compile: unsafe extern "C" fn(Ptr, Error) -> Jit,
    set_lddw: unsafe extern "C" fn(Ptr, Lddw),
    load_aot: unsafe extern "C" fn(Ptr, *const u8, usize) -> Jit,
}

extern "C" {
    fn free(p: Ptr);
    fn strdup(s: *const c_char) -> *mut c_char;
    #[cfg(feature = "llvm")]
    fn register_llvm_vm_factory() -> Option<&'static Llvm>;
}

mod registry {
    #![forbid(unsafe_code)]
    use super::*;

    // Keep helper storage inline with the handle.
    #[allow(clippy::large_enum_variant)]
    pub enum Backend {
        #[cfg(feature = "ubpf")]
        Ubpf(patch::Helpers),
        #[cfg(feature = "llvm")]
        Llvm(&'static Llvm),
    }

    impl Backend {
        pub fn name(&self) -> &'static CStr {
            match self {
                #[cfg(feature = "ubpf")]
                Self::Ubpf(_) => c"ubpf",
                #[cfg(feature = "llvm")]
                Self::Llvm(_) => c"llvm",
            }
        }

        pub fn lookup(
            name: &CStr,
            #[cfg(feature = "llvm")] llvm: impl FnOnce() -> Option<&'static Llvm>,
        ) -> Option<Self> {
            match name.to_bytes() {
                #[cfg(feature = "ubpf")]
                b"ubpf" => Some(Self::Ubpf(patch::Helpers::new())),
                #[cfg(feature = "llvm")]
                b"llvm" => llvm().map(Self::Llvm),
                _ => None,
            }
        }
    }
}
use registry::Backend;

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
    #[cfg(feature = "llvm")]
    exec: Exec,
    backend: Backend,
    slot: &'static Slot<Vm>,
}

// Only an explicit char ** request requires a caller-owned, freeable copy.
unsafe fn message(out: Error, reason: &CStr) {
    if !out.is_null() {
        *out = strdup(reason.as_ptr());
    }
}

// Both backends return malloc-owned diagnostics. Transfer only on failure.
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
    if name.is_null() {
        return null_mut();
    }
    let Some(backend) = Backend::lookup(
        CStr::from_ptr(name),
        #[cfg(feature = "llvm")]
        || register_llvm_vm_factory(),
    ) else {
        return null_mut();
    };
    let Some(slot) = Slot::claim(&VMS) else {
        return null_mut();
    };
    let raw = match &backend {
        #[cfg(feature = "ubpf")]
        Backend::Ubpf(_) => create_ubpf_vm_instance(),
        #[cfg(feature = "llvm")]
        Backend::Llvm(ops) => (ops.create)(),
    };
    if raw.is_null() {
        slot.release();
        return null_mut();
    }
    let vm = slot.storage.get().cast::<Vm>();
    vm.write(Vm {
        slot,
        raw,
        #[cfg(feature = "llvm")]
        exec: match &backend {
            #[cfg(feature = "ubpf")]
            Backend::Ubpf(_) => ubpf_exec,
            Backend::Llvm(ops) => ops.exec,
        },
        backend,
    });
    vm
}

#[no_mangle]
unsafe extern "C" fn ebpf_get_vm_name(vm: *const Vm) -> *const c_char {
    vm.as_ref().map_or(null(), |v| v.backend.name().as_ptr())
}

#[no_mangle]
unsafe extern "C" fn ebpf_destroy(vm: *mut Vm) {
    let Some(v) = vm.as_ref() else { return };
    match &v.backend {
        #[cfg(feature = "ubpf")]
        Backend::Ubpf(_) => ubpf_destroy(v.raw),
        #[cfg(feature = "llvm")]
        Backend::Llvm(ops) => (ops.destroy)(v.raw),
    }
    v.slot.release();
}

#[no_mangle]
unsafe extern "C" fn ebpf_register(vm: *mut Vm, id: u32, name: *const c_char, func: Ptr) -> i32 {
    let Some(v) = vm.as_mut() else { return -1 };
    if name.is_null() {
        return -1;
    }
    match &mut v.backend {
        #[cfg(feature = "ubpf")]
        Backend::Ubpf(h) => register(v.raw, h, id, name, func),
        #[cfg(feature = "llvm")]
        Backend::Llvm(ops) => (ops.register)(v.raw, id, name, func),
    }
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
    match &v.backend {
        #[cfg(feature = "ubpf")]
        Backend::Ubpf(h) => load(v.raw, h, code, len, error),
        #[cfg(feature = "llvm")]
        Backend::Llvm(ops) => with_error(error, |e| (ops.load)(v.raw, code, len, e)),
    }
}

#[no_mangle]
unsafe extern "C" fn ebpf_unload_code(vm: *mut Vm) {
    let Some(v) = vm.as_ref() else { return };
    match &v.backend {
        #[cfg(feature = "ubpf")]
        Backend::Ubpf(_) => ubpf_unload_code(v.raw),
        #[cfg(feature = "llvm")]
        Backend::Llvm(ops) => (ops.unload)(v.raw),
    }
}

#[no_mangle]
unsafe extern "C" fn ebpf_exec(vm: *const Vm, mem: Ptr, len: usize, out: *mut u64) -> i32 {
    let Some(v) = vm.as_ref() else { return -1 };
    if out.is_null() {
        return -1;
    }
    #[cfg(feature = "llvm")]
    let exec = v.exec;
    #[cfg(not(feature = "llvm"))]
    let exec = ubpf_exec;
    exec(v.raw, mem, len, out)
}

#[no_mangle]
unsafe extern "C" fn ebpf_compile(vm: *mut Vm, error: Error) -> Jit {
    let Some(v) = vm.as_ref() else {
        message(error, c"VM instance is null");
        return None;
    };
    with_error(error, |e| match &v.backend {
        #[cfg(feature = "ubpf")]
        Backend::Ubpf(_) => compile(v.raw, e),
        #[cfg(feature = "llvm")]
        Backend::Llvm(ops) => (ops.compile)(v.raw, e),
    })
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
    match &mut v.backend {
        #[cfg(feature = "ubpf")]
        Backend::Ubpf(h) => h.lddw = lddw,
        #[cfg(feature = "llvm")]
        Backend::Llvm(ops) => (ops.set_lddw)(v.raw, lddw),
    }
}

#[cfg(feature = "llvm")]
#[no_mangle]
unsafe extern "C" fn bpftime_llvm_instance(vm: *const Vm) -> Ptr {
    match vm.as_ref() {
        Some(Vm {
            raw,
            backend: Backend::Llvm(_),
            ..
        }) => *raw,
        _ => null_mut(),
    }
}

#[no_mangle]
unsafe extern "C" fn ebpf_load_aot_object(vm: *mut Vm, buf: *const u8, len: usize) -> Jit {
    #[cfg(not(feature = "llvm"))]
    let _ = (vm, buf, len);
    #[cfg(feature = "llvm")]
    if let Some(Vm {
        raw,
        backend: Backend::Llvm(ops),
        ..
    }) = vm.as_ref()
    {
        if !buf.is_null() {
            return (ops.load_aot)(*raw, buf, len);
        }
    }
    None
}

type PrintFn = Option<unsafe extern "C" fn(Ptr, *const c_char, ...) -> i32>;
type BoundsFn = Option<unsafe extern "C" fn(Ptr, u64, u64) -> bool>;

// LLVM has no interpreter bounds checks, error sink, unwind or pointer secret.
macro_rules! ubpf_only {
    ($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty, $fallback:expr, $call:ident($($pass:ident),*)) => {
        #[no_mangle]
        unsafe extern "C" fn $name(vm: *mut Vm, $($arg: $ty),*) -> $ret {
            #[cfg(feature = "ubpf")]
            if let Some(Vm { raw, backend: Backend::Ubpf(_), .. }) = vm.as_ref() {
                return $call(*raw, $($pass),*);
            }
            #[cfg(not(feature = "ubpf"))]
            let _ = (vm, $($arg),*);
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
