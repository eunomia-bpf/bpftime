#ifdef __APPLE__
#define ENTRY _ih_entry
#define ih_dispatch {dispatch}
#define ih_dispatch_fast {fast_dispatch}
.tbss _ih_storage, 600, 3
.section __DATA,__thread_vars,thread_local_variables
.p2align 3
_ih_tls: .quad __tlv_bootstrap, 0, _ih_storage
.text
.p2align 2
.macro func name
  .private_extern _\name
_\name:
  .cfi_startproc
.endm
#else
#define ENTRY ih_entry
.section .tbss,"awT",%nobits
.p2align 3
.hidden ih_tls
.type ih_tls,%tls_object
ih_tls: .zero TLS_SIZE
.size ih_tls,TLS_SIZE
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
#endif
