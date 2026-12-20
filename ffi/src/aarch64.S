.section .tbss,"awT",%nobits
.p2align 3
.hidden ih_tls
.type ih_tls,%tls_object
ih_tls: .zero 1552
.size ih_tls,1552
.text
.hidden ih_dispatch
.hidden ih_tls_address
.global ih_tls_address
.type ih_tls_address,%function
ih_tls_address:
  .cfi_startproc
  mrs x0,tpidr_el0
  adrp x1,:gottprel:ih_tls
  ldr x1,[x1,#:gottprel_lo12:ih_tls]
  add x0,x0,x1
  ret
  .cfi_endproc
.hidden ih_return
.global ih_return
.type ih_return,%function
ih_return:
  .cfi_startproc
  .cfi_undefined x30
  hint #38 // bti jc
  sub sp,sp,#32
  .cfi_adjust_cfa_offset 32
  stp x16,x17,[sp]
  str x30,[sp,#16]
  mov x16,xzr
  b ih_entry
  .cfi_endproc
.hidden ih_override
.global ih_override
.type ih_override,%function
ih_override:
  .cfi_startproc
  .cfi_def_cfa sp,32
  hint #38
  ldp x16,x17,[sp]
  add sp,sp,#32
  .cfi_def_cfa_offset 0
  ret
  .cfi_endproc
.hidden ih_entry
.global ih_entry
.type ih_entry,%function
ih_entry:
  hint #38
  .cfi_startproc
  .cfi_def_cfa sp,32
  sub sp,sp,#768
  .cfi_def_cfa_offset 800
  stp x0,x1,[sp,#0]
  stp x2,x3,[sp,#16]
  stp x4,x5,[sp,#32]
  stp x6,x7,[sp,#48]
  stp x8,x9,[sp,#64]
  stp x10,x11,[sp,#80]
  stp x12,x13,[sp,#96]
  stp x14,x15,[sp,#112]
  stp x16,x17,[sp,#128]
  stp x18,x19,[sp,#144]
  stp x20,x21,[sp,#160]
  stp x22,x23,[sp,#176]
  stp x24,x25,[sp,#192]
  stp x26,x27,[sp,#208]
  stp x28,x29,[sp,#224]
  str x30,[sp,#240]
  .cfi_offset x19,-648
  .cfi_offset x20,-640
  .cfi_offset x21,-632
  .cfi_offset x22,-624
  .cfi_offset x23,-616
  .cfi_offset x24,-608
  .cfi_offset x25,-600
  .cfi_offset x26,-592
  .cfi_offset x27,-584
  .cfi_offset x28,-576
  .cfi_offset x29,-568
  .cfi_offset x30,-560
  mrs x2,nzcv
  str x2,[sp,#248]
  mrs x2,fpcr
  str w2,[sp,#792]
  mrs x2,fpsr
  str w2,[sp,#796]
  stp q0,q1,[sp,#256]
  stp q2,q3,[sp,#288]
  stp q4,q5,[sp,#320]
  stp q6,q7,[sp,#352]
  stp q8,q9,[sp,#384]
  stp q10,q11,[sp,#416]
  stp q12,q13,[sp,#448]
  stp q14,q15,[sp,#480]
  stp q16,q17,[sp,#512]
  stp q18,q19,[sp,#544]
  stp q20,q21,[sp,#576]
  stp q22,q23,[sp,#608]
  stp q24,q25,[sp,#640]
  stp q26,q27,[sp,#672]
  stp q28,q29,[sp,#704]
  stp q30,q31,[sp,#736]
  .cfi_offset 72,-416
  .cfi_offset 73,-400
  .cfi_offset 74,-384
  .cfi_offset 75,-368
  .cfi_offset 76,-352
  .cfi_offset 77,-336
  .cfi_offset 78,-320
  .cfi_offset 79,-304
  mov x0,x16
  mov x1,sp
  bl ih_dispatch
  // x16/x17 are restored in the per-site tail after this indirect branch.
  mov x16,x0
  ldp q0,q1,[sp,#256]
  ldp q2,q3,[sp,#288]
  ldp q4,q5,[sp,#320]
  ldp q6,q7,[sp,#352]
  ldp q8,q9,[sp,#384]
  .cfi_restore 72
  .cfi_restore 73
  ldp q10,q11,[sp,#416]
  .cfi_restore 74
  .cfi_restore 75
  ldp q12,q13,[sp,#448]
  .cfi_restore 76
  .cfi_restore 77
  ldp q14,q15,[sp,#480]
  .cfi_restore 78
  .cfi_restore 79
  ldp q16,q17,[sp,#512]
  ldp q18,q19,[sp,#544]
  ldp q20,q21,[sp,#576]
  ldp q22,q23,[sp,#608]
  ldp q24,q25,[sp,#640]
  ldp q26,q27,[sp,#672]
  ldp q28,q29,[sp,#704]
  ldp q30,q31,[sp,#736]
  ldr w2,[sp,#792]
  msr fpcr,x2
  ldr w2,[sp,#796]
  msr fpsr,x2
  ldr x2,[sp,#248]
  msr nzcv,x2
  ldp x0,x1,[sp,#0]
  ldp x2,x3,[sp,#16]
  ldp x4,x5,[sp,#32]
  ldp x6,x7,[sp,#48]
  ldp x8,x9,[sp,#64]
  ldp x10,x11,[sp,#80]
  ldp x12,x13,[sp,#96]
  ldp x14,x15,[sp,#112]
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
.section .note.GNU-stack,"",%progbits
