# bpftime attach integration

The upstream files reviewed are `attach/base_attach_impl/base_attach_impl.hpp`,
`bpftime_pt_regs.hpp`, and the headers, sources and tests in
`attach/frida_uprobe_attach_impl/`. The design follows
[bpftime#1419](https://github.com/eunomia-bpf/bpftime/issues/1419) and its
[#1412](https://github.com/eunomia-bpf/bpftime/issues/1412) and
[#1417](https://github.com/eunomia-bpf/bpftime/issues/1417) audits. No bpftime source
is changed by this repository.

An implementation of `base_attach_impl` can keep one `ih_site*` and one immutable
callback bundle per resolved function address. Continue resolving ELF file offsets,
symbols and modules in bpftime; this library accepts process virtual addresses.
Link the Rust static archive into the attach target, or load the shared library
before creating threads. Include `include/inline_hook.h`. The only system ABI
requirements are Linux and glibc-compatible TLS/`__errno_location`, plus compiler
memory routines supplied by the host C library. There are no Cargo runtime
package dependencies and neither shipped crate links Rust std.

| bpftime operation | Backend operation |
| --- | --- |
| `ATTACH_UPROBE` (6) | `ih_options.entry` |
| `ATTACH_URETPROBE` (7) | `ih_options.leave` |
| `ATTACH_UPROBE_OVERRIDE` (1008) | `ih_options.replace`; set `overridden=1` only if the BPF helper requests it |
| `ATTACH_UREPLACE` (1009) | `ih_options.replace`; always set `overridden=1` and `override_value` |
| `detach_by_id` | Disable the corresponding listener in the embedding bundle; `ih_detach` when none remain |
| Final destruction | Establish external quiescence, then `ih_reclaim_quiescent`; free the bundle afterwards |

The ABI has one immutable callback per phase. If several BPF links share a
function, bpftime must implement their listener collection and its lifetime
protocol. Do not mutate a vector that callbacks are traversing. Re-enable the
same bundle with `ih_enable`; changing the bundle requires quiescent reclamation
and a new attach. Serialize cold attach/reclaim operations in the manager.
`ih_enable` and `ih_detach` can race with callers; they do not wait for callbacks.

Convert the callback snapshot into bpftime's existing `pt_regs` rather than
forwarding the original through a C function-pointer cast. On x86, `gpr[0..16]`
is `ax,bx,cx,dx,si,di,bp,sp,r8,r9,r10,r11,r12,r13,r14,r15`; `flags` and `ip`
are separate. Initialize `pt_regs` to zero and synthesize x86 user selectors
`cs=0x33`, `ss=0x2b`, matching the current upstream conversion. On arm64 it is `x0..x30,sp`; `flags` contains NZCV; clear the low four PSTATE mode bits for EL0t. `args` exposes
six x86 or eight arm64 integer argument registers, and `retval` is RAX or X0.
On return, `sp` identifies the original entry stack; other registers are the exit
snapshot. No argument count is inferred, so x86 `args[6..8]` are zero. For stack
arguments, use the saved entry stack according to the target's calling convention.
FP/vector arguments continue through the assembly unchanged; their values are
not currently exposed in the callback structure. Snapshot mutations are ignored
except `overridden` and `override_value` during entry/replace.

Install bpftime's `curr_thread_override_return_callback` with a scope guard for
that callback invocation. Its `ctx` can point to the current `ih_context`:

```cpp
static void set_override(void *raw, uint64_t, uint64_t value) noexcept {
    auto *ctx = static_cast<ih_context *>(raw);
    ctx->override_value = value;
    ctx->overridden = 1;
}
```

Restore the previous helper binding when the callback returns. Do not store this
scratch on the shared function entry. Use the existing callback-depth scope for
BPF helper state. The backend independently suppresses callback-induced reentry,
including signals arriving while a callback runs. Suppressed calls execute the
original and do not acquire a return frame. At depth 64, additional return probes
are skipped; their original calls still run. An override skips both the original
function and that invocation's return callback. Return callbacks observe values;
return-value replacement is currently an entry/replace operation only.

First attachment has two explicit modes. `IH_QUIESCENT` requires the manager to
exclude execution of the entire target page(s) while permissions change
RX -> RW -> RX. `IH_LIVE` requires no caller-established quiescence and keeps
the target executable through RX -> RWX -> RX. Kernel denial returns an error;
there is no fallback that removes execute permission from concurrent callers.
Generated trampoline code remains W^X in both modes. Flags zero or unknown flags
return `-95`.

Live x86 patching preserves ENDBR, then requires an eight-byte-aligned patch
address whose first instruction is exactly eight bytes. A single AtomicU64 store
replaces that complete instruction with E9 rel32 plus NOP padding. Alignment also
prevents crossing a cache line. Several short instructions totaling eight bytes
are rejected: a thread could already be executing an interior instruction.
Live arm64 preserves BTI/PACIASP, then accepts only a NOP or direct B; one aligned
AtomicU32 store installs B rel26, followed by data/instruction cache maintenance.
These restricted original instruction classes support concurrent replacement.
Incoming branches into an instruction's interior are outside the function-entry
contract. Other prologues require the quiescent mode. Attach/reclaim cold calls
remain serialized; the library sends no signals and suspends no threads.

Detach retains executable code and callback state. Even zero active callbacks
cannot prove that no thread is between the target branch and the counter
increment, or still in the final instructions after a decrement. Only the caller
can establish final quiescence. Exclude future entries, parked target functions,
return stubs, signal handlers, and threads executing the shared dispatcher before
calling reclaim. Otherwise leave the site mapped. An in-flight return produces
`-16`; that check supplements the external proof and does not replace it.
Keep the target DSO, backend DSO, callbacks and user data alive until reclaim.

There is no cold-plane mutex to inherit across fork. Hook execution, enable and
detach work in a fork child with the calling thread's inherited TLS. Fork must
not overlap an initial page rewrite or final reclaim; the same cold quiescence
contract applies. Callback code and its external state must independently be
fork-safe and async-signal-safe. Never allocate, perform stdio, throw, longjmp,
or change threads/stacks from a callback. Trivial initial-exec TLS uses 1,552
bytes per thread, without lazy allocation, pthread keys or destructors; late
`dlopen` may fail if the loader's static TLS surplus is exhausted.

Failures return negative Linux-style errors. Decoder/relocator/validator errors
leave target bytes unchanged. If restoring RX permissions fails after patching,
`ih_attach` returns the error **and a non-null handle**; keep that recovery handle
and repair page permissions before permitting execution. Reclaim likewise keeps
its handle if restoring RX fails. Never discard a non-null handle on an error.
No error path prints or calls abort.

Current limits: Linux x86_64 SysV and ordinary AAPCS64; integer/pointer override
only; no SVE/SME or AMX callback ABI; no exception/longjmp unwinding through pending
return probes; no automatic frame recovery after nonlocal returns; no arbitrary
mid-function hooks, incoming branches into overwritten bytes, or call/pop PC
materialization. x86 return hooks are rejected when kernel shadow-stack status
is active. IBT landing pads are retained and return dispatch uses a notrack
branch. ARM BTI and PACIASP are retained; signed return-stub pointers use the
original SP and PACA availability from auxv. PACIBSP is not a supported landing
pad. Unknown encodings and out-of-range relocations are rejected. A leading
short function without enough relocatable bytes is rejected rather than using
pre-entry hotpatch padding.

Formal ISA equivalence, a model-checked reclamation protocol, a complete unwind
bridge, bpftime workload A/B runs, automatic final reclamation and Frida
optionalization remain follow-up work. The tests here are functional evidence, not a
formal verification claim.

The optional `ih_pointer_replace(void **slot, void *expected, void *replacement)`
performs an atomic pointer compare/exchange after validating an aligned, readable,
non-executable slot. It temporarily makes RELRO data writable, then restores its
original permissions. The embedding application resolves the actual GOT slot;
this library does not search dynamic symbol tables or intercept loader rebinding.
A mismatch returns `-17`. Reverse expected/replacement to restore the pointer.
The supplied replacement has the target's native ABI; this API does not synthesize
entry/return callbacks. Keep both function modules alive until callers finish.
If restoring permissions fails, inspect the slot: the exchange may already have
succeeded. Native tests exercise the real libc abs GOT entry and its PLT caller;
both architectures test a read-only pointer slot referencing libc abs.
