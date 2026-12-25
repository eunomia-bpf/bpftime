#ifdef __x86_64__
.text
.p2align 12
.globl fixture
.type fixture,@function
fixture:
  endbr64
  .rept 8
  nop
  .endr
  lea (%rdi,%rsi),%rax
  add %rdx,%rax
  add %rcx,%rax
  add %r8,%rax
  add %r9,%rax
  add 8(%rsp),%rax
  ret
.size fixture,.-fixture
.p2align 12
.globl fp_fixture
.type fp_fixture,@function
fp_fixture:
  endbr64
  .rept 8
  nop
  .endr
  addsd %xmm1,%xmm0
  ret
.size fp_fixture,.-fp_fixture
#elif defined(__aarch64__)
.text
.p2align 16
.globl fixture
.type fixture,%function
fixture:
  hint #34
  nop
  add x0,x0,x1
  add x0,x0,x2
  add x0,x0,x3
  add x0,x0,x4
  add x0,x0,x5
  add x0,x0,x6
  ret
.size fixture,.-fixture
.p2align 16
.globl fp_fixture
.type fp_fixture,%function
fp_fixture:
  hint #34
  nop
  fadd d0,d0,d1
  ret
.size fp_fixture,.-fp_fixture
#endif
.section .note.GNU-stack,"",%progbits
#ifdef __x86_64__
.text
.p2align 12
.globl recursive_fixture
.type recursive_fixture,@function
recursive_fixture:
  endbr64
  .rept 8
  nop
  .endr
  test %rdi,%rdi
  jz 1f
  sub $8,%rsp
  sub $1,%rdi
  call recursive_fixture
  add $8,%rsp
  add $1,%rax
  ret
1: xor %eax,%eax
  ret
.size recursive_fixture,.-recursive_fixture
.p2align 12
.globl relative_fixture
.type relative_fixture,@function
relative_fixture:
  endbr64
  mov datum(%rip),%rax
  add %rdi,%rax
  ret
.size relative_fixture,.-relative_fixture
.data
.p2align 3
datum: .quad 19
#elif defined(__aarch64__)
.text
.p2align 16
.globl recursive_fixture
.type recursive_fixture,%function
recursive_fixture:
  hint #34
  nop
  cbz x0,1f
  stp x29,x30,[sp,#-16]!
  sub x0,x0,#1
  bl recursive_fixture
  ldp x29,x30,[sp],#16
  add x0,x0,#1
  ret
1: mov x0,xzr
  ret
.size recursive_fixture,.-recursive_fixture
.p2align 16
.globl relative_fixture
.type relative_fixture,%function
relative_fixture:
  hint #34
  adrp x1,datum
  add x1,x1,:lo12:datum
  ldr x1,[x1]
  add x0,x0,x1
  ret
.size relative_fixture,.-relative_fixture
.p2align 3
datum: .quad 19
.p2align 16
.globl pac_fixture
.type pac_fixture,%function
pac_fixture:
  hint #34
  hint #25 // paciasp
  nop
  add x0,x0,#1
  hint #29 // autiasp
  ret
.size pac_fixture,.-pac_fixture
#endif
#ifdef __x86_64__
.text
.p2align 12
.globl register_fixture
.type register_fixture,@function
register_fixture:
  endbr64
  .rept 8
  nop
  .endr
  setc %al
  movzbl %al,%eax
  add %r10,%rax
  add %r11,%rax
  ret
.globl check_register_fixture
.type check_register_fixture,@function
check_register_fixture:
  sub $8,%rsp
  mov $19,%r10
  mov $22,%r11
  stc
  call register_fixture
  add $8,%rsp
  ret
.p2align 12
.globl redzone_fixture
.type redzone_fixture,@function
redzone_fixture:
  endbr64
  .rept 8
  nop
  .endr
  mov -8(%rsp),%rax
  add -128(%rsp),%rax
  ret
.globl check_redzone_fixture
.type check_redzone_fixture,@function
check_redzone_fixture:
  sub $8,%rsp
  movq $19,-16(%rsp)
  movq $23,-136(%rsp)
  call redzone_fixture
  add $8,%rsp
  ret
.p2align 12
.globl avx_fixture
.type avx_fixture,@function
avx_fixture:
  endbr64
  .rept 8
  nop
  .endr
  vextractf128 $1,%ymm0,%xmm0
  cvttsd2si %xmm0,%rax
  ret
.globl check_avx_fixture
.type check_avx_fixture,@function
check_avx_fixture:
  sub $8,%rsp
  vmovupd avx_values(%rip),%ymm0
  call avx_fixture
  vzeroupper
  add $8,%rsp
  ret
.section .rodata
.p2align 5
avx_values: .double 1,2,42,4
#endif
#ifdef __x86_64__
.text
.p2align 12
.globl rejected_fixture
.type rejected_fixture,@function
rejected_fixture:
  endbr64
  loop rejected_fixture
  .rept 32
  nop
  .endr
#elif defined(__aarch64__)
.text
.p2align 16
.globl rejected_fixture
.type rejected_fixture,%function
rejected_fixture:
  hint #34
  .inst 0x58000000 // Literal load from the word that a patch would overwrite.
  .rept 8
  nop
  .endr
#endif

.text
.p2align 16
.globl live_fixture
#ifdef __x86_64__
.type live_fixture,@function
live_fixture:
  .byte 0x0f,0x1f,0x84,0x00,0x00,0x00,0x00,0x00
  lea 1(%rdi),%rax
  ret
#else
.type live_fixture,%function
live_fixture:
  nop
  add x0,x0,#1
  ret
#endif
.size live_fixture,.-live_fixture
// Quiescent restore removes execute permission. Keep the static patcher off this page.
.p2align 16
