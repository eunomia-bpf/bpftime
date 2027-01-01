// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]

// Keep the syscall ABI and initial-exec recursion guard in one assembly block.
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
    handle_clone3:
    testq %rdi, %rdi
    jz syscall_addr
    cmpq $56, %rsi
    jb syscall_addr
    movq 40(%rdi), %rcx
    testq %rcx, %rcx
    jz syscall_addr
    movq 48(%rdi), %r11
    subq $8, %r11
    jb syscall_addr
    addq %r11, %rcx
    jb syscall_addr
    movq %r11, 48(%rdi)
    testq %r11, %r11
    jz 2f
    movq (%rsp), %r11
    movq %r11, (%rcx)
    2: syscall
    testq %rax, %rax
    jz 1f
    addq $8, 48(%rdi)
    1: ret
    handle_clone:
    testq %rsi, %rsi
    jz syscall_addr
    movq (%rsp), %r11
    subq $8, %rsi
    movq %r11, (%rsi)
    syscall
    addq $8, %rsi
    ret

    # A changed child stack cannot return through a Rust call frame.
    .globl syscall_addr
    .hidden syscall_addr
    syscall_addr:
    syscall
    ret
    "#,
    options(att_syntax)
);

#[cfg(test)]
mod tests {
    use core::sync::atomic::{AtomicUsize, Ordering};

    // Provide the symbols normally emitted by `transformer.rs` (omitted under cfg(test)).
    core::arch::global_asm!(
        r#"
        .pushsection .tbss,"awT",@nobits
        .balign 8
        .globl bpftime_vfork_return_ip, bpftime_syscall_dispatch_active
        .type bpftime_vfork_return_ip,@tls_object
        .type bpftime_syscall_dispatch_active,@tls_object
        bpftime_vfork_return_ip: .zero 8
        bpftime_syscall_dispatch_active: .zero 4
        .popsection
        "#
    );

    #[no_mangle]
    extern "C" fn syscall_hooker_cxx() -> i64 {
        -38
    }

    #[test]
    fn clone_preserves_rsi_in_parent_and_child() {
        static CHILD_RSI: AtomicUsize = AtomicUsize::new(0);
        let mut stack = [0u8; 4096];
        let stack_top = (stack.as_mut_ptr() as usize + stack.len()) & !0xf;
        // 1. Error path: CLONE_THREAD (0x10000) without CLONE_SIGHAND returns -EINVAL (-22).
        let (ret_err, rsi_err): (isize, usize);
        unsafe {
            core::arch::asm!(
                "lea 2f(%rip), %r11",
                "push %r11",
                "push $56",
                "jmp syscall_hooker_asm",
                "2:",
                in("rdi") 0x0001_0000usize,
                inout("rsi") stack_top => rsi_err,
                out("rax") ret_err,
                out("rcx") _,
                out("r11") _,
                options(att_syntax)
            );
        }
        assert_eq!(ret_err, -22);
        assert_eq!(rsi_err, stack_top);

        // 2. Real child path: CLONE_VM (0x100) | SIGCHLD (17).
        let (child_pid, rsi_parent): (isize, usize);
        unsafe {
            core::arch::asm!(
                "lea 3f(%rip), %r11",
                "push %r11",
                "push $56",
                "jmp syscall_hooker_asm",
                "3:",
                "test %rax, %rax",
                "jnz 4f",
                "mov %rsi, (%r9)",
                "mov $60, %rax",
                "xor %rdi, %rdi",
                "syscall",
                "4:",
                in("r9") core::ptr::from_ref(&CHILD_RSI),
                in("rdi") 0x0000_0111usize,
                inout("rsi") stack_top => rsi_parent,
                out("rax") child_pid,
                out("rcx") _,
                out("r11") _,
                options(att_syntax)
            );
        }
        assert!(child_pid > 0, "clone failed with {child_pid}");
        let mut status = 0i32;
        let waited = unsafe {
            bpftime_runtime::sys!(
                SYS_WAIT4,
                child_pid as usize,
                &mut status as *mut i32 as usize,
                0usize,
                0usize
            )
        };
        assert_eq!(waited, child_pid);
        assert_eq!(status, 0);
        assert_eq!(rsi_parent, stack_top);
        assert_eq!(CHILD_RSI.load(Ordering::Acquire), stack_top);
    }
}
