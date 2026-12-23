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
// phase two. The carrier points at PC-1 and its predecessor is 224 bytes later.
.macro caller
  .cfi_def_cfa rsp,0
  // DW_CFA_expression(RIP=16, len=2, DW_OP_breg15(0x7f), sleb(0))
  .cfi_escape DWARF_CFA_EXPRESSION,DWARF_REG_RIP,2,DWARF_OP_BREG_R15,0
  // DW_CFA_expression(R15=15, len=3, DW_OP_breg15(0x7f), sleb(224))
  .cfi_escape DWARF_CFA_EXPRESSION,DWARF_REG_R15,3,DWARF_OP_BREG_R15,DWARF_PREV_CARRIER_LO,DWARF_PREV_CARRIER_HI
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
  lea rsp,[rsp-X86_REDZONE_BYTES]
  .cfi_adjust_cfa_offset X86_REDZONE_BYTES
  push r11
  .cfi_adjust_cfa_offset 8
  mov r11,0
  jmp ENTRY
  .cfi_endproc
// Entered from `ih_entry` when an entry callback overrides the return value.
func ih_override
  .cfi_def_cfa rsp,X86_ENTRY_SPILL_CFA
  endbr64
  lea rsp,[rsp+X86_OVERRIDE_UNWIND]
  .cfi_def_cfa_offset 8
  ret
  .cfi_endproc
#ifndef __APPLE__
.hidden IH_XSAVE_MASK
#endif
.macro xstate op
  mov eax,[rip+IH_XSAVE_MASK]
  test eax,eax
  jz 1f
  xor edx,edx
  \op\()64 [r12]
  jmp 2f
1:
  f\op\()64 [r12]
2:
.endm
// Full-register ABI dispatcher (`ih_entry`, CFA = rbp + 264):
//   [rbp + 136..263] : 128-byte SysV red-zone gap
//   [rbp + 128..135] : original r11 saved by per-site entry stub
//   [rbp + 120..127] : saved RFLAGS (`pushfq`)
//   [rbp +   0..119] : saved 15 GPRs (rax..r15 except rsp/r11)
//   [rbp -   8.. -1] : continuation target returned by `ih_dispatch`
func ih_entry
  .cfi_def_cfa rsp,X86_ENTRY_SPILL_CFA
  endbr64
  .cfi_offset r11,-X86_ENTRY_SPILL_CFA
  pushfq
  .cfi_adjust_cfa_offset 8
  .set depth,152
  .irp r,rax,rcx,rdx,rbx,rbp,rsi,rdi,r8,r9,r10,r12,r13,r14,r15
    push \r
    .cfi_adjust_cfa_offset 8
    .set depth,depth+8
    .cfi_offset \r,-depth
  .endr
  .cfi_def_cfa rsp,X86_FULL_FRAME_CFA
  // Both entry (rsp%16=8) and return (rsp%16=0) share a dynamic alignment.
  mov r13,r11
  mov rbp,rsp
  .cfi_def_cfa rbp,X86_FULL_FRAME_CFA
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
  cmp byte ptr [r12+TLS_SAVE_GUARD_OFF],0
  jne 5f
  mov byte ptr [r12+TLS_SAVE_GUARD_OFF],1
  mov r14,r12
  sub rsp,X86_XSAVE_RESERVE
  and rsp,-64
  mov r12,rsp
  lea rdi,[r12+X86_XSAVE_HEADER_OFF]
  xor eax,eax
  mov ecx,8
  cld
  rep stosq
  xstate xsave
  mov rdi,r11
  mov rsi,rbp
  call ih_dispatch
  // Destination lives below the saved register frame, outside the red zone.
  mov [rbp-8],rax
  xstate xrstor
  mov byte ptr [r14+TLS_SAVE_GUARD_OFF],0
  jmp 6f
5:
  mov rax,[r11+SITE_ORIGINAL_OFF] // Site.original
  mov [rbp-8],rax
6:
  mov rsp,rbp
  .cfi_def_cfa rsp,X86_FULL_FRAME_CFA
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
  notrack jmp qword ptr [rsp-X86_REDZONE_BYTES]
7:
  .cfi_restore_state
  caller
  .cfi_def_cfa rsp,X86_ENTRY_SPILL_CFA
  popfq
  .cfi_adjust_cfa_offset -8
  mov r11,[rsp]
  .cfi_restore r11
  lea rsp,[rsp-X86_REDZONE_BYTES]
  .cfi_adjust_cfa_offset X86_REDZONE_BYTES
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
// Plain CFA/FP/RA stack-frame return stubs (IH_STACK_FRAME):
// No .cfi_signal_frame, no DW_CFA_expression, and zero r15 dependence.
func ih_stack_return
  .cfi_def_cfa rsp,16
  .cfi_offset rbp,-16
  .byte 0x0f,0x1f,0x40,0x00
  endbr64
  pop rbp
  .cfi_def_cfa_offset 8
  .cfi_restore rbp
  lea rsp,[rsp-X86_REDZONE_BYTES]
  .cfi_adjust_cfa_offset X86_REDZONE_BYTES
  push r11
  .cfi_adjust_cfa_offset 8
  mov r11,STACK_RETURN_SENTINEL
  jmp ENTRY
  .cfi_endproc
func ih_stack_enter
  endbr64
  lea rsp,[rsp-16]
  notrack jmp qword ptr [rsp+128]
  .cfi_endproc
.macro stack_fast_return name,lbl,bytes
func \name
  .cfi_def_cfa rsp,16
  .cfi_offset rbp,-16
  .byte 0x0f,0x1f,0x40,0x00
\lbl:
  endbr64
  pop rbp
  .cfi_def_cfa_offset 8
  .cfi_restore rbp
  lea rsp,[rsp-8]
  .cfi_adjust_cfa_offset 8
  push rdx
  .cfi_adjust_cfa_offset 8
  push rax
  .cfi_adjust_cfa_offset 8
  mov r11,STACK_RETURN_SENTINEL
  mov rdi,r11
  mov rsi,rsp
  .if \bytes
    lea rsp,[rsp-\bytes]
    .cfi_adjust_cfa_offset \bytes
    movaps [rsp],xmm0
    movaps [rsp+16],xmm1
  .endif
  call BRIDGE
  .if \bytes
    movaps xmm0,[rsp]
    movaps xmm1,[rsp+16]
    lea rsp,[rsp+\bytes]
    .cfi_adjust_cfa_offset -\bytes
  .endif
  pop rax
  .cfi_adjust_cfa_offset -8
  pop rdx
  .cfi_adjust_cfa_offset -8
  lea rsp,[rsp+8]
  .cfi_adjust_cfa_offset -8
  ret
  .cfi_endproc
.endm
.macro stack_fast_enter name,lbl
func \name
  endbr64
  lea r11,[rip+\lbl]
  mov [rsp-16],r11
  mov r11,[rsp-8]
  mov [rsp-8],rbp
  lea rbp,[rsp-8]
  lea rsp,[rsp-16]
  notrack jmp r11
  .cfi_endproc
.endm
stack_fast_return ih_stack_fast_return,Lstack_fast_ret,32
stack_fast_enter ih_stack_fast_enter,Lstack_fast_ret
stack_fast_return ih_stack_int_return,Lstack_int_ret,0
stack_fast_enter ih_stack_int_enter,Lstack_int_ret
func ih_bridge
  sub rsp,8
  .cfi_adjust_cfa_offset 8
  mov rdx,r15
  mov rcx,rbp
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
