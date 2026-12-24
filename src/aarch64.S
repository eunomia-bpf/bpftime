#include "dispatch.h"
func ih_tls_address
#ifdef __APPLE__
  adrp x0,_ih_tls@TLVPPAGE
  ldr x0,[x0,_ih_tls@TLVPPAGEOFF]
  ldr x8,[x0]
  br x8
#else
  mrs x0,tpidr_el0
  adrp x1,:gottprel:ih_tls
  ldr x1,[x1,#:gottprel_lo12:ih_tls]
  add x0,x0,x1
  ret
#endif
  .cfi_endproc
// Return PC is four bytes inside the FDE, so PC-1 selects this row.
// Signal CFI distinguishes this zero-sized frame from its caller during
// phase two. The carrier points at PC-1 and its predecessor is 224 bytes later.
.macro caller
  .cfi_def_cfa sp,0
  // DW_CFA_expression(X30=30, len=2, DW_OP_breg28(0x8c), sleb(0))
  .cfi_escape DWARF_CFA_EXPRESSION,DWARF_REG_X30,2,DWARF_OP_BREG_X28,0
  // DW_CFA_expression(X28=28, len=3, DW_OP_breg28(0x8c), sleb(224))
  .cfi_escape DWARF_CFA_EXPRESSION,DWARF_REG_X28,3,DWARF_OP_BREG_X28,DWARF_PREV_CARRIER_LO,DWARF_PREV_CARRIER_HI
.endm
func ih_return
  .cfi_signal_frame
  caller
  hint #38 // bti jc
  sub sp,sp,#ARM_ENTRY_STUB_BYTES
  .cfi_adjust_cfa_offset ARM_ENTRY_STUB_BYTES
  stp x16,x17,[sp]
  str x30,[sp,#16]
  mov x16,xzr
  b ENTRY
  .cfi_endproc
func ih_override
  .cfi_def_cfa sp,ARM_ENTRY_STUB_BYTES
  hint #38
  ldp x16,x17,[sp]
  add sp,sp,#ARM_ENTRY_STUB_BYTES
  .cfi_def_cfa_offset 0
  ret
  .cfi_endproc
// Full-register ABI dispatcher (`ih_entry`, CFA = sp + 800):
//   [sp + 768..799] : 32-byte stub spill (x16, x17, x30) + FPCR/FPSR
//   [sp + 256..767] : saved q0..q31 (32 * 16 B = 512 B)
//   [sp + 248..255] : saved NZCV flags
//   [sp + 240..247] : saved x30 (LR)
//   [sp +   0..239] : saved x0..x29 (30 * 8 B = 240 B)
func ih_entry
  .cfi_def_cfa sp,ARM_ENTRY_STUB_BYTES
  hint #38
  sub sp,sp,#ARM_FULL_FRAME_BYTES
  .cfi_def_cfa_offset ARM_FULL_TOTAL_CFA
  .macro pairs op,bank,base,width,i,j,rest:vararg
    \op \bank\i,\bank\j,[sp,#\base+\width*\i]
    .ifc \op\bank,ldpx
      .if \i >= 20
        .cfi_restore x\i
        .cfi_restore x\j
      .endif
    .endif
    .ifnb \rest
      pairs \op,\bank,\base,\width,\rest
    .endif
  .endm
  pairs stp,x,0,8,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29
  str x30,[sp,#240]
  .irp i,19,20,21,22,23,24,25,26,27,28,29,30
    .cfi_offset x\i,-800+8*\i
  .endr
  mrs x2,nzcv
  str x2,[sp,#248]
  mrs x2,fpcr
  str w2,[sp,#792]
  mrs x2,fpsr
  str w2,[sp,#796]
  .macro vectors op
    pairs \op,q,256,16,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
  .endm
  vectors stp
  .irp i,72,73,74,75,76,77,78,79
    .cfi_offset \i,-416+16*(\i-72)
  .endr
  mov x0,x16
  mov x1,sp
  bl ih_dispatch
  // x16/x17 are restored in the per-site tail after this indirect branch.
  mov x16,x0
  mov x17,x1
  vectors ldp
  .irp i,72,73,74,75,76,77,78,79
    .cfi_restore \i
  .endr
  ldr w2,[sp,#792]
  msr fpcr,x2
  ldr w2,[sp,#796]
  msr fpsr,x2
  ldr x2,[sp,#248]
  msr nzcv,x2
  pairs ldp,x,0,8,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
#ifdef __APPLE__
  ldr x19,[sp,#152] // Darwin reserves x18.
#else
  ldp x18,x19,[sp,#144]
#endif
  .cfi_restore x19
  pairs ldp,x,0,8,20,21,22,23,24,25,26,27,28,29
  ldr x30,[sp,#240]
  .cfi_restore x30
  add sp,sp,#ARM_FULL_FRAME_BYTES
  .cfi_def_cfa_offset ARM_ENTRY_STUB_BYTES
  br x16
  .cfi_endproc

func ih_fast_override
  hint #38
  ret
  .cfi_endproc

.macro spill op,leave,vec
  pairs \op,x,64*\leave*\vec,8,0,1,2,3,4,5,6,7
  .if !\leave
    \op x8,x30,[sp,#64]
  .endif
  .if \vec
    \op q0,q1,[sp,#80*(1-\leave)]
    \op q2,q3,[sp,#112-80*\leave]
    .if !\leave
      \op q4,q5,[sp,#144]
      \op q6,q7,[sp,#176]
    .endif
  .endif
.endm
.macro fast name,leave,vec,size
func \name
  .if \leave
    .cfi_signal_frame
    caller
  .endif
  hint #38
  sub sp,sp,#\size
  .cfi_adjust_cfa_offset \size
  spill stp,\leave,\vec
  .if \leave
    mov x0,xzr
  .else
    .cfi_offset x30,72-\size
    mov x0,x16
  .endif
  add x1,sp,#64*\leave*\vec
  bl BRIDGE
  mov x16,x0
  spill ldp,\leave,\vec
  add sp,sp,#\size
  .cfi_def_cfa_offset 0
  br x16
  .cfi_endproc
.endm
fast ih_fast_entry,0,1,208
fast ih_fast_return,1,1,128
fast ih_int_entry,0,0,80
fast ih_int_return,1,0,64
// Plain CFA/FP/LR stack-frame return stubs (IH_STACK_FRAME):
// No .cfi_signal_frame, no DW_CFA_expression, and zero x28 dependence.
func ih_stack_return
  .cfi_def_cfa sp,16
  .cfi_offset x29,-16
  .cfi_offset x30,-8
  nop
  hint #38
  ldp x29,x30,[sp],#16
  .cfi_def_cfa_offset 0
  .cfi_restore x29
  .cfi_restore x30
  sub sp,sp,#ARM_ENTRY_STUB_BYTES
  .cfi_adjust_cfa_offset ARM_ENTRY_STUB_BYTES
  stp x16,x17,[sp]
  str x30,[sp,#16]
  mov x16,#STACK_RETURN_SENTINEL
  b ENTRY
  .cfi_endproc
func ih_stack_enter
  hint #38
  sub sp,sp,#16
  ldr x16,[sp,#32]
  stp x29,x30,[sp,#32]
  add x29,sp,#32
  mov x30,x17
  ldr x17,[sp,#16]
  str x17,[sp]
  ldr x17,[sp,#24]
  str x17,[sp,#8]
  br x16
  .cfi_endproc
.macro stack_fast_return name,vec,size
func \name
  .cfi_def_cfa sp,16
  .cfi_offset x29,-16
  .cfi_offset x30,-8
  nop
  hint #38
  ldp x29,x30,[sp],#16
  .cfi_def_cfa_offset 0
  .cfi_restore x29
  .cfi_restore x30
  sub sp,sp,#\size
  .cfi_adjust_cfa_offset \size
  spill stp,1,\vec
  str x30,[sp,#\size-16]
  .cfi_offset x30,-16
  mov x0,#STACK_RETURN_SENTINEL
  add x1,sp,#64*\vec
  bl BRIDGE
  ldr x30,[sp,#\size-16]
  .cfi_restore x30
  spill ldp,1,\vec
  add sp,sp,#\size
  .cfi_def_cfa_offset 0
  ret
  .cfi_endproc
.endm
stack_fast_return ih_stack_fast_return,1,144
stack_fast_return ih_stack_int_return,0,80
func ih_stack_fast_enter
  hint #38
  stp x29,x30,[sp,#-16]!
  mov x29,sp
  mov x30,x9
  br x17
  .cfi_endproc
func ih_bridge
  sub sp,sp,#32
  .cfi_def_cfa_offset 32
  str x30,[sp]
  .cfi_offset x30,-32
  mov x2,x28
  mov x3,x29
  add x4,sp,#8
  bl ih_dispatch_fast
  mov x28,x1
  ldp x17,x9,[sp,#8]
  ldr x30,[sp]
  .cfi_restore x30
  add sp,sp,#32
  .cfi_def_cfa_offset 0
  ret
  .cfi_endproc
#ifndef __APPLE__
.section .note.GNU-stack,"",%progbits
#endif
