// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
#[cfg(target_arch = "x86_64")]
use crate::{executable, x86_decode::*};
use bpftime_attach_common::linux::{self, dlmopen, dlopen, dlsym};
use bpftime_attach_common::{preload_main, syscall_entry};
use bpftime_runtime::*;
use core::ffi::*;
use core::mem::{transmute, MaybeUninit};
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering::*};

#[cfg(target_arch = "x86_64")]
extern "C" {
    fn syscall_hooker_asm();
    fn syscall_addr();
}

// Keep the two exported TLS slots even on architectures without a trampoline.
core::arch::global_asm!(
    r#"
    .pushsection .tbss,"awT",@nobits
    .balign 8
    .globl bpftime_vfork_return_ip, bpftime_syscall_dispatch_active
    .type bpftime_vfork_return_ip,@tls_object
    .type bpftime_syscall_dispatch_active,@tls_object
    .size bpftime_vfork_return_ip,8
    .size bpftime_syscall_dispatch_active,4
    bpftime_vfork_return_ip: .zero 8
    bpftime_syscall_dispatch_active: .zero 4
    .popsection
"#
);

// Ordinary calls can use the same kernel ABI as the other Linux backends.
#[cfg(target_arch = "x86_64")]
syscall_entry! {
    #[no_mangle]
    call_orig_syscall(call) {
        let [nr, a, b, c, d, e, f, ..] = call;
        unsafe { linux::raw(nr as usize, [a, b, c, d, e, f].map(|v| v as usize)) as i64 }
    }
}

// Zero-initialized in .bss; null resolves lazily to call_orig_syscall on x86_64.
static HOOK: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());

// Retain the existing LP64 exports for consumers of the original header.
#[export_name = "_ZN7bpftime13get_call_hookEv"]
extern "C" fn get_call_hook() -> Addr {
    let hook = HOOK.load(Acquire);
    #[cfg(target_arch = "x86_64")]
    return_if!(hook.is_null(), call_orig_syscall as Addr);
    hook
}

#[export_name = "_ZN7bpftime13set_call_hookEPFlllllllllllE"]
extern "C" fn set_call_hook(hook: Addr) {
    HOOK.store(hook, Release);
}

syscall_entry! {
    #[no_mangle]
    syscall_hooker_cxx(call) {
        unsafe { linux::invoke(get_call_hook().cast(), &call) }
    }
}

preload_main!(dlsym, main = MAIN, |_| false, init_agent(None, None));

fn log(level: i32, message: &[u8]) {
    if env(c"BPFTIME_LOG_OUTPUT", |v| v.is_some_and(|b| !b.is_empty())) {
        unsafe { log_emit(level, message) };
    }
}

fn agent_so<'a>(buf: &'a mut Path, fallback: Option<&'a CStr>) -> Option<&'a CStr> {
    env(c"AGENT_SO", |val| match val {
        Some(b) => {
            buf.get_mut(..b.len())?.copy_from_slice(b);
            CStr::from_bytes_until_nul(buf.get(..=b.len())?).ok()
        }
        None => fallback.filter(|s| !s.is_empty()),
    })
}

fn init_agent(fallback: Option<&CStr>, resident: Option<&mut MaybeUninit<i32>>) {
    if let Some(flag) = resident {
        flag.write(1);
    }
    let mut buf = [0; 4096];
    let path = some_or_return!(agent_so(&mut buf, fallback), log(4, b"Missing AGENT_SO"));
    // Preload must share libc with the host to preserve its pthread key slots.
    let injected = MAIN.load(Acquire).is_null();
    let handle = if injected && env(c"BPFTIME_AGENT_USE_DLOPEN", |v| v.is_none()) {
        unsafe { dlmopen(-1, path.as_ptr(), 2) } // LM_ID_NEWLM, RTLD_NOW | RTLD_LOCAL
    } else {
        unsafe { dlopen(path.as_ptr(), 2) }
    };
    return_if!(handle.is_null(), log(4, b"Failed to open agent"));
    let symbol = |name: &CStr| unsafe { dlsym(handle, name.as_ptr()) };
    let flag = symbol(c"bpftime_agent_injected").cast::<AtomicBool>();
    if let Some(flag) = unsafe { flag.as_ref() } {
        flag.store(injected, Release);
    }
    let setup = symbol(c"_bpftime__setup_syscall_trace_callback");
    let mut hook = get_call_hook();
    if setup.is_null() {
        hook = symbol(c"bpftime_syscall_server__dispatch_raw_syscall");
        return_if!(hook.is_null(), log(5, b"No syscall callback entry point"));
    } else {
        unsafe { transmute::<Addr, unsafe extern "C" fn(&mut Addr)>(setup)(&mut hook) };
    }
    set_call_hook(hook);
    if env(c"BPFTIME_SKIP_TEXT_SEGMENT_TRACER", |v| v.is_some()) {
        log(2, b"Rootless opt-out: skipping text-segment syscall tracer");
    } else {
        #[cfg(target_arch = "x86_64")]
        return_if!(patch_segments(Some(path)));
        log(4, b"Syscall tracing unavailable");
    }
}

/// # Safety
/// If non-null, `data` must point to a valid NUL-terminated library path string and
/// `resident` must be aligned and writable for an `i32`.
#[no_mangle]
unsafe extern "C" fn bpftime_agent_main(data: Str, resident: Option<&mut MaybeUninit<i32>>) {
    let fallback = (!data.is_null()).then(|| unsafe { CStr::from_ptr(data) });
    init_agent(fallback, resident);
}

#[cfg(target_arch = "x86_64")]
fn alloc_trampoline() -> Option<usize> {
    // push %rax; movabs $handler, %rax; jmp *%rax
    let mut jump = [0x50u8, 0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xe0];
    jump[3..11].copy_from_slice(&(syscall_hooker_asm as Addr as usize).to_le_bytes());
    // Older kernels may ignore MAP_FIXED_NOREPLACE.
    let exact = |addr, len, prot, flags| {
        unsafe { linux::MappedRegion::map(addr, len, prot, flags, -1) }
            .filter(|m| m.as_ptr() as usize == addr)
    };
    let (map, len, perm, message): (_, _, _, &[u8]) = if let Some(page) = exact(0, PAGE, 7, 0x32) {
        unsafe { linux::write_page(page.as_ptr(), COUNT, &jump) };
        (page, PAGE, 4, b"Page zero setted up..")
    } else {
        let mut addrs = (0x10000..0x10000000usize).step_by(0x10000);
        let low = addrs.find_map(|addr| exact(addr, LOW_SIZE, 3, 0x100022))?;
        // Fresh, private, zero-filled RW mapping. Publish only after both writes.
        fill_slots(unsafe { &mut *low.as_ptr().cast() }, &jump);
        (low, LOW_SIZE, 5, b"Using rootless low syscall trampoline")
    };
    let rc = unsafe { linux::mprotect(map.as_ptr().cast(), len, perm) };
    return_if!(rc != 0, None);
    log(2, message);
    Some(map.leak()) // Rewritten calls need the trampoline for process lifetime.
}

#[cfg(target_arch = "x86_64")]
fn patch_segments(excluded: Option<&CStr>) -> bool {
    let base = some_or_return!(alloc_trampoline(), false);
    let own = setup_syscall_tracer as Addr as usize;
    let skip = syscall_addr as *const u8;
    executable::scan(excluded, |range, perm| {
        let overlaps = base != 0 && range.start < base + LOW_SIZE && range.end > base;
        return_if!(range.contains(&own) || overlaps);
        let p = range.start as *mut u8;
        let protect = |prot| unsafe { linux::mprotect(p.cast(), range.len(), prot) == 0 };
        return_if!(!protect(7), log(4, b"Skipping syscall rewrite of segment"));
        // End the read borrow before either store. Only the decoded operands
        // may be modified, never claim exclusive access to the entire segment.
        let mut offset = 0;
        let window = |i| unsafe { core::slice::from_raw_parts(p.add(i), range.len() - i) };
        while let Some((pc, target)) = next_patch(window(offset), base, skip) {
            // The decoder checked both operands within this window.
            if let Some((imm, slot)) = target {
                unsafe { p.add(offset + imm).cast::<u32>().write_unaligned(slot) };
            }
            unsafe { p.add(offset + pc).cast::<u16>().write_unaligned(0xd0ff) }; // call *%rax
            offset += pc + 2;
        }
        if !protect(perm) {
            log(4, b"Failed to restore executable segment permissions");
        }
    });
    true
}

// The loader must keep the mappings stable and quiescent during patching.
#[export_name = "_ZN7bpftime20setup_syscall_tracerEv"]
extern "C" fn setup_syscall_tracer() -> bool {
    #[cfg(target_arch = "x86_64")]
    return patch_segments(agent_so(&mut [0; 4096], None));
    #[cfg(not(target_arch = "x86_64"))]
    false
}
