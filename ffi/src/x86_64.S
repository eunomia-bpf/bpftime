.section .tbss,"awT",@nobits
.p2align 6
.hidden ih_tls
.type ih_tls,@tls_object
ih_tls: .zero 1552
// Per-thread dispatch guard and 64-byte-aligned extended state (through ZMM31).
.zero 48
.zero 2688
.size ih_tls,4288
.text
.hidden ih_dispatch
.hidden ih_tls_address
.global ih_tls_address
.type ih_tls_address,@function
ih_tls_address:
  .cfi_startproc
  mov rax, qword ptr fs:0
  add rax, qword ptr [rip+ih_tls@gottpoff]
  ret
  .cfi_endproc
.hidden ih_return
.global ih_return
.type ih_return,@function
ih_return:
  .cfi_startproc
  .cfi_undefined rip
  endbr64
  lea rsp,[rsp-128]
  .cfi_adjust_cfa_offset 128
  push r11
  .cfi_adjust_cfa_offset 8
  mov r11,0
  jmp ih_entry
  .cfi_endproc
.hidden ih_override
.global ih_override
.type ih_override,@function
ih_override:
  .cfi_startproc
  .cfi_def_cfa rsp,144
  endbr64
  lea rsp,[rsp+136]
  .cfi_def_cfa_offset 8
  ret
  .cfi_endproc
.hidden IH_XSAVE_MASK
.hidden ih_entry
.global ih_entry
.type ih_entry,@function
ih_entry:
  .cfi_startproc
  .cfi_def_cfa rsp,144
  endbr64
  .cfi_offset r11,-144
  pushfq
  .cfi_adjust_cfa_offset 8
  push rax
  .cfi_adjust_cfa_offset 8
  .cfi_offset rax,-160
  push rcx
  .cfi_adjust_cfa_offset 8
  .cfi_offset rcx,-168
  push rdx
  .cfi_adjust_cfa_offset 8
  .cfi_offset rdx,-176
  push rbx
  .cfi_adjust_cfa_offset 8
  .cfi_offset rbx,-184
  push rbp
  .cfi_adjust_cfa_offset 8
  .cfi_offset rbp,-192
  push rsi
  .cfi_adjust_cfa_offset 8
  .cfi_offset rsi,-200
  push rdi
  .cfi_adjust_cfa_offset 8
  .cfi_offset rdi,-208
  push r8
  .cfi_adjust_cfa_offset 8
  .cfi_offset r8,-216
  push r9
  .cfi_adjust_cfa_offset 8
  .cfi_offset r9,-224
  push r10
  .cfi_adjust_cfa_offset 8
  .cfi_offset r10,-232
  push r12
  .cfi_adjust_cfa_offset 8
  .cfi_offset r12,-240
  push r13
  .cfi_adjust_cfa_offset 8
  .cfi_offset r13,-248
  push r14
  .cfi_adjust_cfa_offset 8
  .cfi_offset r14,-256
  push r15
  .cfi_adjust_cfa_offset 8
  .cfi_offset r15,-264
  .cfi_def_cfa rsp,264
  // Both entry (rsp%16=8) and return (rsp%16=0) share a dynamic alignment.
  mov r13,r11
  mov rbp,rsp
  .cfi_def_cfa rbp,264
  mov r12,qword ptr fs:0
  add r12,qword ptr [rip+ih_tls@gottpoff]
  // A nested entry cannot reserve a return while the outer save is live.
  cmp byte ptr [r12+1552],0
  jne .Lnested
  mov byte ptr [r12+1552],1
  add r12,1600
  and rsp,-16
  mov eax,[rip+IH_XSAVE_MASK]
  test eax,eax
  jz 1f
  xor edx,edx
  // The standard-format header starts zeroed in .tbss. XSAVE maintains
  // XSTATE_BV and no other format or component mask shares this area.
  xsave64 [r12]
  jmp 2f
1:
  fxsave64 [r12]
2:
  mov rdi,r11
  mov rsi,rbp
  cld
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
  mov byte ptr [r12-48],0
  jmp .Lrestore
.Lnested:
  mov rax,[r11+40] // Site.original
  mov [rbp-8],rax
.Lrestore:
  mov rsp,rbp
  .cfi_def_cfa rsp,264
  pop r15
  .cfi_adjust_cfa_offset -8
  .cfi_restore r15
  pop r14
  .cfi_adjust_cfa_offset -8
  .cfi_restore r14
  test r13,r13 // zero only on the return path, pops preserve ZF
  pop r13
  .cfi_adjust_cfa_offset -8
  .cfi_restore r13
  pop r12
  .cfi_adjust_cfa_offset -8
  .cfi_restore r12
  pop r10
  .cfi_adjust_cfa_offset -8
  .cfi_restore r10
  pop r9
  .cfi_adjust_cfa_offset -8
  .cfi_restore r9
  pop r8
  .cfi_adjust_cfa_offset -8
  .cfi_restore r8
  pop rdi
  .cfi_adjust_cfa_offset -8
  .cfi_restore rdi
  pop rsi
  .cfi_adjust_cfa_offset -8
  .cfi_restore rsi
  pop rbp
  .cfi_adjust_cfa_offset -8
  .cfi_restore rbp
  pop rbx
  .cfi_adjust_cfa_offset -8
  .cfi_restore rbx
  pop rdx
  .cfi_adjust_cfa_offset -8
  .cfi_restore rdx
  pop rcx
  .cfi_adjust_cfa_offset -8
  .cfi_restore rcx
  pop rax
  .cfi_adjust_cfa_offset -8
  .cfi_restore rax
  jz .Lresume
  .cfi_remember_state
  popfq
  .cfi_adjust_cfa_offset -8
  mov r11,[rsp]
  .cfi_restore r11
  // The destination stays inside the current red zone until the branch.
  // Each entry continuation restores the remaining 136 bytes of stack.
  notrack jmp qword ptr [rsp-128]
.Lresume:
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
.section .note.GNU-stack,"",@progbits
