#ifdef __APPLE__
#include "darwin.h"
func ih_tls_address
#define IH_XSAVE_MASK {mask}
  mov rdi,[rip+_ih_tls@TLVP]
  jmp [rdi]
#else
#define ENTRY ih_entry
.section .tbss,"awT",@nobits
.p2align 3
.hidden ih_tls
.type ih_tls,@tls_object
ih_tls: .zero 593
.size ih_tls,593
.text
.hidden ih_dispatch
.hidden ih_dispatch_fast
.macro func name
  .hidden \name
  .global \name
  .type \name,@function
\name:
  .cfi_startproc
.endm
func ih_tls_address
  mov rax, qword ptr fs:0
  add rax, qword ptr [rip+ih_tls@gottpoff]
  ret
#endif
  .cfi_endproc
func ih_return
  .cfi_undefined rip
  endbr64
  lea rsp,[rsp-128]
  .cfi_adjust_cfa_offset 128
  push r11
  .cfi_adjust_cfa_offset 8
  mov r11,0
  jmp ENTRY
  .cfi_endproc
func ih_override
  .cfi_def_cfa rsp,144
  endbr64
  lea rsp,[rsp+136]
  .cfi_def_cfa_offset 8
  ret
  .cfi_endproc
#ifndef __APPLE__
.hidden IH_XSAVE_MASK
#endif
func ih_entry
  .cfi_def_cfa rsp,144
  endbr64
  .cfi_offset r11,-144
  pushfq
  .cfi_adjust_cfa_offset 8
  .set depth,152
  .irp r,rax,rcx,rdx,rbx,rbp,rsi,rdi,r8,r9,r10,r12,r13,r14,r15
    push \r
    .cfi_adjust_cfa_offset 8
    .set depth,depth+8
    .cfi_offset \r,-depth
  .endr
  .cfi_def_cfa rsp,264
  // Both entry (rsp%16=8) and return (rsp%16=0) share a dynamic alignment.
  mov r13,r11
  mov rbp,rsp
  .cfi_def_cfa rbp,264
#ifdef __APPLE__
  and rsp,-16
  call _ih_tls_address
  mov r12,rax
  mov r11,r13
#else
  mov r12,qword ptr fs:0
  add r12,qword ptr [rip+ih_tls@gottpoff]
#endif
  // A nested entry cannot reserve a return while the outer save is live.
  cmp byte ptr [r12+592],0
  jne 5f
  mov byte ptr [r12+592],1
  mov r14,r12
  sub rsp,2696
  and rsp,-64
  mov r12,rsp
  lea rdi,[r12+512]
  xor eax,eax
  mov ecx,8
  cld
  rep stosq
  mov eax,[rip+IH_XSAVE_MASK]
  test eax,eax
  jz 1f
  xor edx,edx
  xsave64 [r12]
  jmp 2f
1:
  fxsave64 [r12]
2:
  mov rdi,r11
  mov rsi,rbp
  call ih_dispatch
  // Destination lives below the saved register frame, outside the red zone.
  mov [rbp-8],rax
  mov eax,[rip+IH_XSAVE_MASK]
  test eax,eax
  jz 3f
  xor edx,edx
  xrstor64 [r12]
  jmp 4f
3:
  fxrstor64 [r12]
4:
  mov byte ptr [r14+592],0
  jmp 6f
5:
  mov rax,[r11+40] // Site.original
  mov [rbp-8],rax
6:
  mov rsp,rbp
  .cfi_def_cfa rsp,264
  .irp r,r15,r14,r13,r12,r10,r9,r8,rdi,rsi,rbp,rbx,rdx,rcx,rax
    .ifc \r,r13
      test r13,r13
    .endif
    pop \r
    .cfi_adjust_cfa_offset -8
    .cfi_restore \r
  .endr
  jz 7f
  .cfi_remember_state
  popfq
  .cfi_adjust_cfa_offset -8
  mov r11,[rsp]
  .cfi_restore r11
  // The destination stays inside the current red zone until the branch.
  // Each entry continuation restores the remaining 136 bytes of stack.
  notrack jmp qword ptr [rsp-128]
7:
  .cfi_restore_state
  .cfi_undefined rip
  popfq
  .cfi_adjust_cfa_offset -8
  mov r11,[rsp]
  .cfi_restore r11
  lea rsp,[rsp-128]
  .cfi_adjust_cfa_offset 128
  ret 256
  .cfi_endproc

func ih_fast_override
  endbr64
  ret
  .cfi_endproc

.macro fast name,leave,bytes
func \name
  endbr64
  .if \leave
    .cfi_undefined rip
    push rdx
    push rax
    mov r11,0
  .else
    lea rsp,[rsp-8]
    .irp r,r10,rax,r9,r8,rcx,rdx,rsi,rdi
      push \r
    .endr
  .endif
  .cfi_adjust_cfa_offset 72-56*\leave
  mov rdi,r11
  mov rsi,rsp
  .if \bytes
    lea rsp,[rsp-\bytes]
    .cfi_adjust_cfa_offset \bytes
    .irp i,0,1,2,3,4,5,6,7
      .if 16*\i < \bytes
        movaps [rsp+16*\i],xmm\i
      .endif
    .endr
  .endif
  call ih_dispatch_fast
  mov r11,rax
  .if \bytes
    .irp i,0,1,2,3,4,5,6,7
      .if 16*\i < \bytes
        movaps xmm\i,[rsp+16*\i]
      .endif
    .endr
    lea rsp,[rsp+\bytes]
    .cfi_adjust_cfa_offset -\bytes
  .endif
  .if \leave
    pop rax
    pop rdx
  .else
    .irp r,rdi,rsi,rdx,rcx,r8,r9,rax,r10
      pop \r
    .endr
    lea rsp,[rsp+8]
  .endif
  .cfi_adjust_cfa_offset -72+56*\leave
  notrack jmp r11
  .cfi_endproc
.endm
fast ih_fast_entry,0,128
fast ih_fast_return,1,32
fast ih_int_entry,0,0
fast ih_int_return,1,0
#ifndef __APPLE__
.section .note.GNU-stack,"",@progbits
#endif
