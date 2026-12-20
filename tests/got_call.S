.text
.global call
.type call,%function
call:
#if defined(__x86_64__)
 jmp abs@PLT
#else
 b abs
#endif
.section .note.GNU-stack,"",%progbits
