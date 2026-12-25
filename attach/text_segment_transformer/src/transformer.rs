// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
#[cfg(target_arch = "x86_64")]
use crate::x86_decode::{mappings, next_patch, COUNT, SLOT};
use bpftime_attach_common::linux::{dlmopen, dlopen, dlsym, getenv};
#[cfg(target_arch = "x86_64")]
use bpftime_attach_common::linux::{mprotect, realpath, write_page, MappedRegion};
use bpftime_attach_common::{Addr, Str};
use bpftime_runtime::*;
use core::ffi::{c_void, CStr};
use core::mem::transmute;
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering::*};

// Keep the two exported TLS slots even on architectures without a trampoline.
core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",@nobits",
    ".balign 8",
    ".globl bpftime_vfork_return_ip, bpftime_syscall_dispatch_active",
    ".type bpftime_vfork_return_ip,@tls_object",
    ".type bpftime_syscall_dispatch_active,@tls_object",
    ".size bpftime_vfork_return_ip,8",
    ".size bpftime_syscall_dispatch_active,4",
    "bpftime_vfork_return_ip: .zero 8",
    "bpftime_syscall_dispatch_active: .zero 4",
    ".popsection",
);

// Keep the syscall ABI and initial-exec recursion guard in one assembly block.
#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(
    r#"
    .text
    .hidden call_orig_syscall
    .globl syscall_hooker_asm
    .type syscall_hooker_asm,@function
    syscall_hooker_asm:
    pop %rax
    cmp $15, %rax
    je handle_rt_sigreturn
    cmp $56, %rax
    je handle_clone
    cmp $435, %rax
    je handle_clone3
    cmp $57, %rax
    je syscall_addr
    cmp $58, %rax
    je handle_vfork
    movq bpftime_syscall_dispatch_active@gottpoff(%rip), %rcx
    cmpl $0, %fs:(%rcx)
    jne syscall_addr
    movl $1, %fs:(%rcx)
    # Save the application stack for the trace context and final return.
    pushq %rbp
    movq %rsp, %rbp
    andq $-16, %rsp
    pushq %rdi
    pushq %rsi
    pushq %rdx
    pushq %r10
    pushq %r8
    pushq %r9
    # Stack arguments in reverse order: frame pointer, SP, PC, sixth argument.
    pushq (%rbp)
    leaq 16(%rbp), %r11
    pushq %r11
    pushq 8(%rbp)
    pushq %r9
    # Shift the live arguments before inserting the syscall number.
    movq %r8, %r9
    movq %r10, %r8
    movq %rdx, %rcx
    movq %rsi, %rdx
    movq %rdi, %rsi
    movq %rax, %rdi
    call syscall_hooker_cxx
    movq bpftime_syscall_dispatch_active@gottpoff(%rip), %rcx
    movl $0, %fs:(%rcx)
    addq $32, %rsp
    popq %r9
    popq %r8
    popq %r10
    popq %rdx
    popq %rsi
    popq %rdi
    leave
    ret
    .size syscall_hooker_asm, .-syscall_hooker_asm
    # A changed child stack cannot return through a Rust call frame.
    .globl syscall_addr
    .hidden syscall_addr
    syscall_addr:
    syscall
    ret
    # Remove the inserted call frame before restoring the signal context.
    handle_rt_sigreturn:
    addq $8, %rsp
    syscall
    ud2
    # Both processes share the stack until exec. Save the continuation in TLS.
    handle_vfork:
    popq %r11
    movq bpftime_vfork_return_ip@gottpoff(%rip), %rcx
    movq %r11, %fs:(%rcx)
    syscall
    movq bpftime_vfork_return_ip@gottpoff(%rip), %rcx
    jmp *%fs:(%rcx)
    # Seed a fresh child stack with the original continuation.
    handle_clone:
    testq %rsi, %rsi
    jz syscall_addr
    subq $8, %rsi
    movq %rsi, %rcx
    seed_stack:
    movq (%rsp), %r11
    movq %r11, (%rcx)
    jmp syscall_addr
    handle_clone3:
    movq 40(%rdi), %rcx
    testq %rcx, %rcx
    jz syscall_addr
    cmpq $8, 48(%rdi)
    jb syscall_addr
    subq $8, 48(%rdi)
    addq 48(%rdi), %rcx
    jmp seed_stack
    "#,
    options(att_syntax)
);

// Ordinary calls can use the same kernel ABI as the other Linux backends.
#[cfg(target_arch = "x86_64")]
bpftime_attach_common::syscall_entry! {
    #[no_mangle]
    call_orig_syscall(call) {
        let [nr, a, b, c, d, e, f, ..] = call;
        // SAFETY: Arguments arrive straight from the intercepted Linux syscall.
        unsafe { bpftime_attach_common::sys::raw(nr as usize, [a, b, c, d, e, f].map(|v| v as usize)) as i64 }
    }
}

#[cfg(target_arch = "x86_64")]
static HOOK: AtomicPtr<c_void> = AtomicPtr::new(call_orig_syscall as Addr);
#[cfg(not(target_arch = "x86_64"))]
static HOOK: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());

// Retain the existing LP64 exports for consumers of the original header.
#[export_name = "_ZN7bpftime13get_call_hookEv"]
extern "C" fn get_call_hook() -> Addr {
    HOOK.load(Acquire)
}

#[export_name = "_ZN7bpftime13set_call_hookEPFlllllllllllE"]
extern "C" fn set_call_hook(hook: Addr) {
    HOOK.store(hook, Release);
}

bpftime_attach_common::syscall_entry! {
    #[no_mangle]
    syscall_hooker_cxx(call) {
        // SAFETY: HOOK is initialized to call_orig_syscall or a validated callback.
        unsafe { bpftime_attach_common::linux::invoke(get_call_hook().cast(), &call) }
    }
}

bpftime_attach_common::preload_main!(dlsym, main = MAIN, |_| false, unsafe {
    bpftime_agent_main(c"".as_ptr(), &mut 0)
});

// The environment is stable during loader setup. Never retain its storage.
fn variable(name: &CStr) -> Str {
    unsafe { getenv(name.as_ptr()) }
}

fn log(level: i32, message: &[u8]) {
    let out = variable(c"BPFTIME_LOG_OUTPUT");
    // SAFETY: getenv returns null or a live C string from the process environment.
    unsafe {
        if !out.is_null() && *out != 0 {
            log_emit(level, message);
        }
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_agent_main(data: Str, resident: *mut i32) {
    // SAFETY: Caller supplies optional resident/data pointers and a valid agent path.
    unsafe {
        if !resident.is_null() {
            resident.write(1);
        }
        let path = match variable(c"AGENT_SO") {
            p if !p.is_null() => p,
            _ if !data.is_null() && *data != 0 => data,
            _ => return log(4, b"Missing AGENT_SO"),
        };
        // Preload must share libc with the host to preserve its pthread key slots.
        let injected = MAIN.load(Acquire).is_null();
        let handle = if injected && variable(c"BPFTIME_AGENT_USE_DLOPEN").is_null() {
            dlmopen(-1, path, 2) // LM_ID_NEWLM, RTLD_NOW | RTLD_LOCAL
        } else {
            dlopen(path, 2)
        };
        return_if!(handle.is_null(), log(4, b"Failed to open agent"));
        let symbol = |name: &CStr| dlsym(handle, name.as_ptr());
        if let Some(flag) = symbol(c"bpftime_agent_injected")
            .cast::<AtomicBool>()
            .as_ref()
        {
            flag.store(injected, Release);
        }
        let setup = symbol(c"_bpftime__setup_syscall_trace_callback");
        let mut hook = get_call_hook();
        if setup.is_null() {
            hook = symbol(c"bpftime_syscall_server__dispatch_raw_syscall");
            return_if!(hook.is_null(), log(5, b"No syscall callback entry point"));
        } else {
            transmute::<Addr, unsafe extern "C" fn(&mut Addr)>(setup)(&mut hook);
        }
        set_call_hook(hook);
        if !variable(c"BPFTIME_SKIP_TEXT_SEGMENT_TRACER").is_null() {
            log(2, b"Rootless opt-out: skipping text-segment syscall tracer");
        } else if !setup_syscall_tracer() {
            log(4, b"Syscall tracing unavailable");
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[export_name = "_ZN7bpftime20setup_syscall_tracerEv"]
extern "C" fn setup_syscall_tracer() -> bool {
    false
}

// The loader must keep the mappings stable and quiescent during patching.
#[cfg(target_arch = "x86_64")]
#[export_name = "_ZN7bpftime20setup_syscall_tracerEv"]
unsafe extern "C" fn setup_syscall_tracer() -> bool {
    const PAGE: usize = 4096;
    const LOW_SIZE: usize = (COUNT * SLOT + 12).next_multiple_of(PAGE);
    extern "C" {
        fn syscall_hooker_asm();
        fn syscall_addr();
    }
    let path = variable(c"AGENT_SO");
    // push %rax; movabs $handler, %rax; jmp *%rax
    let mut jump = [0x50u8, 0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xe0];
    jump[3..11].copy_from_slice(&(syscall_hooker_asm as Addr as usize).to_le_bytes());
    // Older kernels may ignore MAP_FIXED_NOREPLACE.
    let exact = |addr, len, prot, flags| {
        // SAFETY: Fixed address mappings are only accepted at the requested unused page.
        unsafe { MappedRegion::map(addr, len, prot, flags, -1) }
            .filter(|m| m.as_ptr() as usize == addr)
    };
    let (map, len, perm, message): (_, _, _, &[u8]) = if let Some(page) = exact(0, PAGE, 7, 0x32) {
        // SAFETY: page zero is mapped RWX for COUNT NOPs followed by the 13-byte jump.
        unsafe { write_page(page.as_ptr(), COUNT, &jump) };
        (page, PAGE, 4, b"Page zero setted up..")
    } else {
        let low = (0x10000..0x10000000usize)
            .step_by(0x10000)
            .find_map(|addr| exact(addr, LOW_SIZE, 3, 0x100022));
        let page = some_or_return!(low, false);
        // Fresh, private, zero-filled RW mapping. Publish only after both writes.
        let buf: &mut [u8; LOW_SIZE] = unsafe { &mut *page.as_ptr().cast() };
        let (slots, common) = buf.split_at_mut(COUNT * SLOT);
        for (nr, slot) in slots.as_chunks_mut::<SLOT>().0.iter_mut().enumerate() {
            // mov $nr, %eax; push %rax; jmp common
            let [n0, n1, n2, n3] = (nr as u32).to_le_bytes();
            let [d0, d1, d2, d3] = (((COUNT - nr) * SLOT - 11) as u32).to_le_bytes();
            slot.fill(0x90);
            slot[..11].copy_from_slice(&[0xb8, n0, n1, n2, n3, 0x50, 0xe9, d0, d1, d2, d3]);
        }
        common[..12].copy_from_slice(&jump[1..]);
        (page, LOW_SIZE, 5, b"Using rootless low syscall trampoline")
    };
    // SAFETY: Trampoline bytes are initialized; tighten permissions before leaking.
    return_if!(
        unsafe { mprotect(map.as_ptr().cast(), len, perm) } != 0,
        false
    );
    log(2, message);
    let base = map.leak(); // Rewritten calls need the trampoline for process lifetime.

    let mut buf = [0; 4096];
    let excluded = if path.is_null() {
        c""
    } else {
        // SAFETY: path is a valid C string from AGENT_SO; buf holds realpath output.
        unsafe {
            let p = realpath(path, &mut buf);
            CStr::from_ptr(if p.is_null() { path } else { p })
        }
    };
    let (own, skip) = (
        setup_syscall_tracer as Addr as usize,
        syscall_addr as *const u8,
    );
    let visit = mappings(excluded.to_bytes(), |range, perm| {
        let overlaps = range.start < base + LOW_SIZE && range.end > base;
        return_if!(range.contains(&own) || (base != 0 && overlaps));
        let p = range.start as *mut u8;
        // SAFETY: Loader guarantees mappings are quiescent during rewrite; restore perm after.
        if unsafe { mprotect(p.cast(), range.len(), 7) } != 0 {
            return log(4, b"Skipping syscall rewrite of segment");
        }
        // End the read borrow before either store. Only the decoded operands
        // may be modified, never claim exclusive access to the entire segment.
        let mut offset = 0;
        while let Some((pc, target)) = next_patch(
            unsafe { core::slice::from_raw_parts(p.add(offset), range.len() - offset) },
            base,
            skip,
        ) {
            // The decoder checked both operands within this window.
            unsafe {
                let start = p.add(offset);
                if let Some((imm, slot)) = target {
                    start.add(imm).cast::<u32>().write_unaligned(slot);
                }
                start.add(pc).cast::<u16>().write_unaligned(0xd0ff); // call *%rax
            }
            offset += pc + 2;
        }
        if unsafe { mprotect(p.cast(), range.len(), perm) } != 0 {
            log(4, b"Failed to restore executable segment permissions");
        }
    });
    bpftime_attach_common::lines::<8192>(bpftime_attach_common::maps::reader(), visit);
    true
}
