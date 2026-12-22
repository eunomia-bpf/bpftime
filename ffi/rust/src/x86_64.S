#include "dispatch.h"
func ih_tls_address
#ifdef __APPLE__
#define IH_XSAVE_MASK {mask}
  mov rdi,[rip+_ih_tls@TLVP]
  jmp [rdi]
#else
  mov rax, qword ptr fs:0
  add rax, qword ptr [rip+ih_tls@gottpoff]
  ret
#endif
  .cfi_endproc
// Return PC is four bytes inside the FDE, so PC-1 selects this row.
// Signal CFI distinguishes this zero-sized frame from its caller during
// phase two. The carrier points at PC-1 and its predecessor is 584 bytes later.
.macro caller
  .cfi_def_cfa rsp,0
  .cfi_escape 0x10,16,2,0x7f,0
  .cfi_escape 0x10,15,3,0x7f,0xc8,0x04
.endm

// PC at the next symbol selects this ordinary FDE via PC-1. No extra
// instructions execute on the signal-frame path.
.macro prefix name
#ifndef __APPLE__
  func ih_plain_\name
  caller
  endbr64
  .cfi_endproc
#endif
.endm
prefix return
func ih_return
  .cfi_signal_frame
  caller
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
  caller
  .cfi_def_cfa rsp,144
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
  .if \leave
    .cfi_signal_frame
    caller
  .endif
  endbr64
  .if \leave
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
  call BRIDGE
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
prefix fast_return
fast ih_fast_return,1,32
fast ih_int_entry,0,0
prefix int_return
fast ih_int_return,1,0
func ih_bridge
  sub rsp,8
  .cfi_adjust_cfa_offset 8
  mov rdx,r15
  call ih_dispatch_fast
  mov r15,rdx
  add rsp,8
  .cfi_adjust_cfa_offset -8
  ret
  .cfi_endproc
#ifndef __APPLE__
// libunwind.so.8 restores signal frames via a kernel signal context.
// Compare actual providers. Both weak symbols may be absent.
.weak _Unwind_RaiseException
.weak __libunwind_Unwind_RaiseException
func ih_return_offset
  mov eax,4
  mov rdx,[rip+__libunwind_Unwind_RaiseException@GOTPCREL]
  test rdx,rdx
  jz 8f
  cmp rdx,[rip+_Unwind_RaiseException@GOTPCREL]
  jne 8f
  xor eax,eax
8:
  ret
  .cfi_endproc
.section .note.GNU-stack,"",@progbits
#endif
