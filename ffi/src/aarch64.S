#ifdef __APPLE__
#include "darwin.h"
func ih_tls_address
  adrp x0,_ih_tls@TLVPPAGE
  ldr x0,[x0,_ih_tls@TLVPPAGEOFF]
  ldr x8,[x0]
  br x8
#else
#define ENTRY ih_entry
.section .tbss,"awT",%nobits
.p2align 3
.hidden ih_tls
.type ih_tls,%tls_object
ih_tls: .zero 592
.size ih_tls,592
.text
.hidden ih_dispatch
.hidden ih_dispatch_fast
.macro func name
  .hidden \name
  .global \name
  .type \name,%function
\name:
  .cfi_startproc
.endm
func ih_tls_address
  mrs x0,tpidr_el0
  adrp x1,:gottprel:ih_tls
  ldr x1,[x1,#:gottprel_lo12:ih_tls]
  add x0,x0,x1
  ret
#endif
  .cfi_endproc
func ih_return
  .cfi_undefined x30
  hint #38 // bti jc
  sub sp,sp,#32
  .cfi_adjust_cfa_offset 32
  stp x16,x17,[sp]
  str x30,[sp,#16]
  mov x16,xzr
  b ENTRY
  .cfi_endproc
func ih_override
  .cfi_def_cfa sp,32
  hint #38
  ldp x16,x17,[sp]
  add sp,sp,#32
  .cfi_def_cfa_offset 0
  ret
  .cfi_endproc
func ih_entry
  .cfi_def_cfa sp,32
  hint #38
  sub sp,sp,#768
  .cfi_def_cfa_offset 800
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
  add sp,sp,#768
  .cfi_def_cfa_offset 32
  br x16
  .cfi_endproc

func ih_fast_override
  hint #38
  ret
  .cfi_endproc

.macro spill op,leave,vec
  pairs \op,x,0,8,0,1,2,3,4,5,6,7
  .if !\leave
    \op x8,x30,[sp,#64]
  .endif
  .if \vec
    \op q0,q1,[sp,#80-16*\leave]
    \op q2,q3,[sp,#112-16*\leave]
    .if !\leave
      \op q4,q5,[sp,#144]
      \op q6,q7,[sp,#176]
    .endif
  .endif
.endm
.macro fast name,leave,vec,size
func \name
  hint #38
  sub sp,sp,#\size
  .cfi_adjust_cfa_offset \size
  spill stp,\leave,\vec
  .if \leave
    .cfi_undefined x30
    mov x0,xzr
  .else
    .cfi_offset x30,72-\size
    mov x0,x16
  .endif
  mov x1,sp
  bl ih_dispatch_fast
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
#ifndef __APPLE__
.section .note.GNU-stack,"",%progbits
#endif
