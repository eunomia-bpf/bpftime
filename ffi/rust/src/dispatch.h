// Shared assembly dispatcher definitions for Linux ELF (x86_64/aarch64)
// and Darwin Mach-O (x86_64/arm64). Every constant below is machine-checked
// against `core/src/abi.rs`, `ffi/rust/src/lib.rs`, and the Lean 4 proofs
// by `tests/check_asm_proof_sync.py`.
//
// TLS block layout (`Tls`, 592 bytes, initial-exec / Mach-O TLV):
//   [  0 .. 223] : Frames.returns[0..28]    (28 * 8 B saved return PCs)
//   [224 .. 231] : Frames.previous[0]       (carrier predecessor chain, +224)
//   [236]        : Tls.saving               (u8 reentrancy guard during XSAVE)
//   [240 .. 591] : remaining Tls frame state (verified <= 600 B PT_TLS)

#define TLS_SIZE 592
#define TLS_SAVE_GUARD_OFF 236
#define SITE_ORIGINAL_OFF 40
#define STACK_RETURN_SENTINEL 1

// DWARF CFI opcodes and register numbers used by the return-probe `caller` macro
#define DWARF_CFA_EXPRESSION 0x10
#define DWARF_PREV_CARRIER_LO 0xe0
#define DWARF_PREV_CARRIER_HI 0x01

// x86_64 DWARF register numbers & frame geometry
#define DWARF_REG_R15 15
#define DWARF_REG_RIP 16
#define DWARF_OP_BREG_R15 0x7f
#define X86_REDZONE_BYTES 128
#define X86_ENTRY_SPILL_CFA 144
#define X86_OVERRIDE_UNWIND 136
#define X86_FULL_FRAME_CFA 264
#define X86_XSAVE_RESERVE 2696
#define X86_XSAVE_HEADER_OFF 512

// AArch64 DWARF register numbers & frame geometry
#define DWARF_REG_X28 28
#define DWARF_REG_X30 30
#define DWARF_OP_BREG_X28 0x8c
#define ARM_ENTRY_STUB_BYTES 32
#define ARM_FULL_FRAME_BYTES 768
#define ARM_FULL_TOTAL_CFA 800

#ifdef __APPLE__
#define ENTRY _ih_entry
#define BRIDGE _ih_bridge
#define ih_dispatch {dispatch}
#define ih_dispatch_fast {fast_dispatch}
.tbss _ih_storage, TLS_SIZE, 3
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
#define BRIDGE ih_bridge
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
