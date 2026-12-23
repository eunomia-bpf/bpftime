// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
pub const COUNT: usize = 512;

// Rust cannot dereference a null pointer, even when page zero is mapped.
// The destination must be writable for COUNT NOPs and the entire jump.
pub unsafe fn write_page(page: *mut u8, jump: &[u8; 13]) {
    unsafe {
        core::arch::asm!("rep stosb", "mov rcx, 13", "rep movsb",
        inout("rdi") page => _, inout("rcx") COUNT => _,
        in("al") 0x90u8, inout("rsi") jump.as_ptr() => _, options(nostack))
    };
}

#[test]
fn page_zero_layout() {
    let mut page = [0; 4096];
    let jump = [0x50, 0x48, 0xb8, 1, 2, 3, 4, 5, 6, 7, 8, 0xff, 0xe0];
    unsafe { write_page(page.as_mut_ptr(), &jump) };
    assert_eq!(&page[..COUNT], &[0x90; COUNT]);
    assert_eq!(&page[COUNT..COUNT + 13], &jump);
    assert_eq!(page[COUNT + 13], 0);
}

// Keep the syscall ABI and initial-exec recursion guard in one assembly block.
#[cfg(not(test))]
core::arch::global_asm!(
    r#"
    .text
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
    movq %rsp, %r11
    pushq %rbp
    pushq %r11
    movq %rsp, %rbp
    andq $-16, %rsp
    pushq %rax
    pushq %rdi
    pushq %rsi
    pushq %rdx
    pushq %r10
    pushq %r8
    pushq %r9
    movq 48(%rsp), %rdi
    movq 40(%rsp), %rsi
    movq 32(%rsp), %rdx
    movq 24(%rsp), %rcx
    movq 16(%rsp), %r8
    movq 8(%rsp), %r9
    # Stack arguments in reverse order: frame pointer, SP, PC, sixth argument.
    subq $8, %rsp
    pushq 8(%rbp)
    movq 0(%rbp), %r11
    leaq 8(%r11), %r11
    pushq %r11
    movq 0(%rbp), %r11
    pushq (%r11)
    pushq 32(%rsp)
    call syscall_hooker_cxx
    movq bpftime_syscall_dispatch_active@gottpoff(%rip), %rcx
    movl $0, %fs:(%rcx)
    movq %rax, %r11
    movq 80(%rsp), %rdi
    movq 72(%rsp), %rsi
    movq 64(%rsp), %rdx
    movq 56(%rsp), %r10
    movq 48(%rsp), %r8
    movq 40(%rsp), %r9
    movq %r11, %rax
    movq 0(%rbp), %rcx
    movq 8(%rbp), %rbp
    movq %rcx, %rsp
    ret
    .size syscall_hooker_asm, .-syscall_hooker_asm
    .globl call_orig_syscall
    .type call_orig_syscall,@function
    call_orig_syscall:
    movq %rdi, %rax
    movq %rsi, %rdi
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %r10
    movq %r9, %r8
    movq 8(%rsp),%r9
    .globl syscall_addr
    .hidden syscall_addr
    syscall_addr:
    syscall
    ret
    .size call_orig_syscall, .-call_orig_syscall
    # Remove the inserted call frame before restoring the signal context.
    handle_rt_sigreturn:
    addq $8, %rsp
    syscall
    ud2
    # Both processes share the stack until exec. Save the continuation in TLS.
    handle_vfork:
    movq (%rsp), %r11
    movq bpftime_vfork_return_ip@gottpoff(%rip), %rcx
    movq %r11, %fs:(%rcx)
    addq $8, %rsp
    syscall
    movq bpftime_vfork_return_ip@gottpoff(%rip), %rcx
    jmp *%fs:(%rcx)
    # Seed a fresh child stack with the original continuation.
    handle_clone:
    testq %rsi, %rsi
    jz syscall_addr
    movq (%rsp), %r11
    subq $8, %rsi
    movq %r11, (%rsi)
    jmp syscall_addr
    handle_clone3:
    movq 40(%rdi), %rcx
    testq %rcx, %rcx
    jz syscall_addr
    cmpq $8, 48(%rdi)
    jb syscall_addr
    addq 48(%rdi), %rcx
    movq (%rsp), %r11
    subq $8, %rcx
    movq %r11, (%rcx)
    subq $8, 48(%rdi)
    jmp syscall_addr
    "#,
    options(att_syntax)
);
