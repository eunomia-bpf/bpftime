.section .tbss,"awT",%nobits
.p2align 3
.hidden ih_tls
.type ih_tls,%tls_object
ih_tls: .zero 1552
.size ih_tls,1552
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
  .cfi_endproc
func ih_return
  .cfi_undefined x30
  hint #38 // bti jc
  sub sp,sp,#32
  .cfi_adjust_cfa_offset 32
  stp x16,x17,[sp]
  str x30,[sp,#16]
  mov x16,xzr
  b ih_entry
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
  .macro gprs op
    \op x0,x1,[sp,#0]
    \op x2,x3,[sp,#16]
    \op x4,x5,[sp,#32]
    \op x6,x7,[sp,#48]
    \op x8,x9,[sp,#64]
    \op x10,x11,[sp,#80]
    \op x12,x13,[sp,#96]
    \op x14,x15,[sp,#112]
  .endm
  gprs stp
  stp x16,x17,[sp,#128]
  stp x18,x19,[sp,#144]
  stp x20,x21,[sp,#160]
  stp x22,x23,[sp,#176]
  stp x24,x25,[sp,#192]
  stp x26,x27,[sp,#208]
  stp x28,x29,[sp,#224]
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
    \op q0,q1,[sp,#256]
    \op q2,q3,[sp,#288]
    \op q4,q5,[sp,#320]
    \op q6,q7,[sp,#352]
    \op q8,q9,[sp,#384]
    \op q10,q11,[sp,#416]
    \op q12,q13,[sp,#448]
    \op q14,q15,[sp,#480]
    \op q16,q17,[sp,#512]
    \op q18,q19,[sp,#544]
    \op q20,q21,[sp,#576]
    \op q22,q23,[sp,#608]
    \op q24,q25,[sp,#640]
    \op q26,q27,[sp,#672]
    \op q28,q29,[sp,#704]
    \op q30,q31,[sp,#736]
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
  gprs ldp
  ldp x18,x19,[sp,#144]
  .cfi_restore x19
  ldp x20,x21,[sp,#160]
  .cfi_restore x20
  .cfi_restore x21
  ldp x22,x23,[sp,#176]
  .cfi_restore x22
  .cfi_restore x23
  ldp x24,x25,[sp,#192]
  .cfi_restore x24
  .cfi_restore x25
  ldp x26,x27,[sp,#208]
  .cfi_restore x26
  .cfi_restore x27
  ldp x28,x29,[sp,#224]
  .cfi_restore x28
  .cfi_restore x29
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
  \op x0,x1,[sp]
  \op x2,x3,[sp,#16]
  \op x4,x5,[sp,#32]
  \op x6,x7,[sp,#48]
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
.section .note.GNU-stack,"",%progbits
