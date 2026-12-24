#ifndef INLINE_HOOK_H
#define INLINE_HOOK_H
#include <stddef.h>
#include <stdint.h>
struct ih_site;
typedef struct ih_site ih_site;
typedef struct ih_context {
    uint64_t args[8], retval, sp, ip, flags, override_value, overridden;
    /* x86: ax,bx,cx,dx,si,di,bp,sp,r8..r15; remaining slots zero.
     * arm64: x0..x30,sp. Observational; changes are ignored. */
    uint64_t gpr[32];
} ih_context;
typedef void (*ih_callback)(ih_context *, void *);
typedef struct ih_options {
    ih_callback entry, leave, replace;
    void *user;
    uint64_t flags;
} ih_options;
/* Serialize cold control operations. IH_QUIESCENT requires idle target pages.
 * IH_LIVE leaves text executable (RX -> RWX -> RX) and trampolines W^X.
 * No thread stops for x86-64 single instructions of 5-8 bytes contained in
 * an aligned qword, or for AArch64 NOP/B/BL/BRK after BTI/PACIASP.
 * For other relocatable entries Linux masks the writer's signals. With
 * multiple threads it borrows a default RT signal (64 down to 37) to park
 * up to 1024 siblings outside the patch window. Keep that signal unused
 * and its disposition stable. Busy or unsupported rendezvous returns -16
 * or -95 before any write. On -5 (signal cleanup failure), keep the library
 * loaded, the signal reserved and any non-null handle for quiescent reclaim.
 * Exclude foreign CLONE_VM executors and suspended
 * signal/fiber contexts that could resume inside the displaced window. */
#define IH_QUIESCENT UINT64_C(1)
#define IH_LIVE UINT64_C(2)
/* x86 only, combine with IH_LIVE: caller owns unreachable five-byte NOP/INT3
 * padding before an aligned 66 90 entry. No incoming branches into padding. */
#define IH_HOTPATCH UINT64_C(4)
/* Fast modes require standard function entry. Expose live frame pointer
 * gpr[6] (x86) / gpr[29] (arm64), and sp plus gpr[7] / gpr[31]. Other gpr
 * slots and flags are zero. Leave exposes retval and ip. No x87 or wide vectors.
 * INT_ONLY requires the entire callback chain to leave FP/SIMD untouched. */
#define IH_FAST_ABI UINT64_C(8)
#define IH_INT_ONLY UINT64_C(16)
/* Push a standard 16-byte ABI stack frame on uretprobe entry with plain
 * CFA/FP/RA DWARF CFI and no r15/x28 carrier dependency, enabling eBPF DWARF
 * stack-delta and frame-pointer unwinders across nested calls. Requires target
 * functions with register-only arguments (no stack-passed args, non-variadic). */
#define IH_STACK_FRAME UINT64_C(32)
int ih_attach(void *target, const ih_options *, ih_site **out);
/* Nonblocking logical detach; callbacks already selected may finish afterwards.
 * Keep callback/user/module lifetime until quiescent reclamation. */
int ih_detach(ih_site *);
int ih_enable(ih_site *);
/* NULL stops new reservations. Pending returns sample leave again and always pop.
 * Keep prior callbacks alive through quiescence. Active x86 SHSTK rejects non-NULL. */
int ih_set_leave(ih_site *, ih_callback);
/* Returns the saved caller return PC of the current leave callback, or 0 outside one. */
uintptr_t ih_saved_return_pc(void);
/* Resolves a redirected return-stub PC against pending frames on the current thread
 * during a callback. Pass a cursor initialized to SIZE_MAX across an inner-to-outer
 * stack walk; frames below min_sp are skipped. Returns pc unchanged outside callbacks
 * or when no pending frame matches. */
uintptr_t ih_resolve_return_pc(uintptr_t pc, uintptr_t min_sp, size_t *cursor);
/* Restore original bytes and unmap. Caller excludes all executions, including
 * pending return stubs and threads between a branch and the active increment. */
int ih_reclaim_quiescent(ih_site *);
/* Optional GOT/data-slot substitution; caller resolves the slot and supplies an
 * ABI-compatible replacement. No dispatch or generated code on this path.
 * Aligned readable non-executable slots only; RELRO pages are temporarily RW.
 * Compare/exchange mismatch returns -17. Serialize cold operations and keep both
 * function modules alive while any caller may use them. Restore using the same
 * operation with expected/replacement reversed. If permission restoration fails,
 * the swap may have succeeded: inspect the slot and repair permissions. */
/* macOS: ih_got_find returns -95. Supply a resolved, unsigned slot directly.
 * Linux: exact loaded-module name, empty string for the main PIE.
 * Bind eagerly (-z now / LD_BIND_NOW); keep the loader and modules stable during
 * control operations. No loader calls occur on the hook path. */
int ih_got_find(const char *module, const char *symbol, void ***slot);
/* IH_LIVE only. Wrap an eagerly bound slot with entry/leave/replace callbacks.
 * No target code writes. Same detach/enable/quiescent reclaim contract as inline.
 * Entry and override support CET shadow stacks; leave rejects active SHSTK. */
int ih_got_attach(void **slot, const ih_options *, ih_site **out);
int ih_pointer_replace(void **slot, void *expected, void *replacement);
/* Errors: -22 invalid, -95 unsupported/unsafe, -34 displacement range,
 * -28 capacity, -74 validation, -17 duplicate, -16 busy; raw Linux errors otherwise.
 * On RX restoration failure, attach returns a negative code AND a nonnull handle
 * to retain recovery state. The caller must repair page permissions before execution. */
#endif
