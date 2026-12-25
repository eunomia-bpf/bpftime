.section probes,"ax",@progbits
.p2align 12
.byte 0x90,0x90,0x90
.byte 0x90,0xcc,0x90,0xcc,0x90
.global hot
.type hot,@function
hot:
.byte 0x66,0x90
lea 1(%rdi),%eax
ret
.section .note.GNU-stack,"",@progbits
