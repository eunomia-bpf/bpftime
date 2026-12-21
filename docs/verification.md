# Verification scope

The Lean 4.36 package checks both instruction sets and the extracted safe
core. The core has 1,616 of 3,000 production lines (53.87%). The remainder is
921 ABI Rust lines, 377 assembly lines, 22 build script lines and 64 header
lines. The line count includes comments and blank lines.

## Round 11 checks

The differential suite runs 119 linked x86-64 programs (5,962 steps)
and 147 AArch64 programs (10,113 steps). Each comparison checks one
final observation or a fault at the expected PC. The suite covers all
64 combinations of CF/PF/AF/ZF/SF/OF, both x86 Jcc widths, arithmetic
boundary cases, all 16 Arm conditions across all NZCV combinations,
page crossings, displacement limits, RIP stores and loads, scalar and
vector literals, guard operations and FXSAVE/FXRSTOR. Fault cases include
UD2, misaligned MOVAPS, an unallocated Arm word and BRK. The x86 fixture
initializes FS before the comparison. PAC authentication, XSAVE hardware
variants and exhaustive opcode coverage remain outside this test.
Run `python3 tests/isa_diff.py aarch64` on Arm Linux for native execution.

### Independent branch vectors

[The branch check](../tests/isa_spec.py) verifies SHA-256 digests before
running selected upstream Lean definitions with a scalar state adapter.
It checks the local decoder output and steps, including condition selection,
destination, flags and fault status, at five signed displacements per width.

- [x86lean condition codes](https://github.com/jyh/x86lean/blob/a27d5c2c185610c1b7aba965b9c9bb9c23b08512/X86/Syntax.lean#L1103-L1131)
  and the [Jcc execution rule](https://github.com/jyh/x86lean/blob/a27d5c2c185610c1b7aba965b9c9bb9c23b08512/X86/Semantics.lean#L4831-L4832)
  follow the Intel SDM. The adapter supplies canonical PCs and normalized
  signed offsets. The 5,120 cases span 32 flag combinations, 16 conditions
  and two widths. AF does not participate in Jcc.
- [LNSym B.cond](https://github.com/leanprover/LNSym/blob/9dbef107d4ffc5d1e9b0816c5b3f70d97c4de57e/Arm/Insts/BR/Cond_branch_imm.lean)
  computes the condition and the PC-relative offset from imm19. The 1,280
  cases span 16 NZCV values and 16 conditions.

The inputs pair known encodings with their instruction fields. Upstream
decoders, exception systems and full packages are outside this comparison.
These 6,400 vectors are separate from the Linux and QEMU counts.

The negative tests count rejected inputs separately from recovery checks.
They cover instruction windows, relocation ranges, bounded ELF metadata
and relocation tables, registry reuse, stack overflow, API flags, slot
permissions, active reclamation, signals during a parked callback and
concurrent forks. The Arm relocator consumes complete words. Short Arm
inputs are checked at the byte-window boundary. Verbatim copying does
not imply that an arbitrary AArch64 word is architecturally valid.
These are finite test counts, with no universal rejection claim.

The separate Miri job uses nightly-2026-11-25 for the core tests including
atomic return-stack operations. It scales down generated corpora and keeps
the exhaustive retention schedules. The external decoder and host tools
remain in stable CI. A full Miri run reported a Stacked Borrows violation
in iced-x86 1.22.0 at decoder/handlers/legacy.rs:58. The gate excludes
that integration target and does not check assembly or the C ABI.

## Round 9 measurement

Pinned x86-64 CPU 0 medians and differences from full mode, in ns per call.
See [test conditions](results.md#round-9-late-loading-and-live-return-probes).

| Path | Full | IH_FAST_ABI | Drop | IH_INT_ONLY | Drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inline entry | 115.13 | 31.05 | 84.08 | 31.35 | 83.78 |
| Inline return | 234.71 | 69.94 | 164.77 | 69.62 | 165.09 |
| Inline override | 114.99 | 30.63 | 84.36 | 31.11 | 83.88 |
| GOT entry | 115.65 | 30.24 | 85.41 | 31.33 | 84.32 |
| GOT return | 234.98 | 68.34 | 166.64 | 69.01 | 165.97 |
| GOT override | 115.03 | 31.10 | 83.93 | 30.46 | 84.57 |

## Reproduction

Use cargo-hax 0.5.1 with the pinned Aeneas backend. The extraction runs
sequentially with a 3,900,000 KiB virtual memory limit. For the exact tool
versions, caches and dependency sources see [CI](../.github/workflows/ci.yml).

```sh
./verification/extract.sh
git diff --exit-code -- verification
(cd verification && lake build && lake build isa-check)
python3 tests/check_asm_proof_sync.py x86_64
python3 tests/check_asm_proof_sync.py aarch64
python3 tests/isa_diff.py
python3 tests/isa_spec.py
```

The [package root](../verification/InlineHookCore.lean) imports the generated
files, both external templates and all proof modules. It rejects any
declaration whose transitive dependencies include axioms other than
`propext`, `Classical.choice` and `Quot.sound`. The instruction interpreters
use Std. The extraction retains its pinned translation libraries.

The audit finds 92 of 92 functions in theorem statements and reaches all 92
through dependencies. It counts extracted functions after filtering generated trait,
match and loop helpers. It counts names in theorem types separately from
functions reached through the extracted definitions they reference. It
requires 100% direct references and complete transitive reach.
A name can occur only in a hypothesis. These counts measure dependencies,
not total correctness, termination or coverage of individual branches.

## Instructions and control flow

The [instruction files](../verification/InlineHookCore/Isa) implement
byte-addressed little-endian memory, decoding, single steps and repeated
fetch and execution. Unsupported instructions set a fault flag. Memory
accesses assume mapped, ordinary memory. Privilege faults, asynchronous
exceptions and the concurrency of code publication are outside this semantics.

* AArch64 branch relocation connects the extracted function to execution
  for B and BL. The `arm_relocated_fetch` theorem derives the
  classification from the word loaded in memory. For the 19-bit and
  14-bit groups it reduces both steps to the same operation
  and destination with their respective fallthrough addresses. These
  groups include conditional, compare and test branches, literal loads
  and prefetch. ADR and ADRP preserve the destination register and
  reconstructed address, including page rounding. PACIASP takes a signing function, with identity as the
  default. This leaves key handling and authentication outside the proof.
* On x86-64, the last successful emitter produces the returned block.
  The instruction lemmas cover relative conditions, RIP operands, calls
  and the pre-entry jump. They do not establish that every emitted byte
  stream meets the instruction lemmas' hypotheses. The length decoder
  accepts more forms than the interpreter, including vector instructions.
* CALL pushes the following instruction address. BL writes it to x30.
  Relocation therefore changes these values. Branches inside an x86 block
  can also transfer to remapped instruction boundaries. Unconditional
  equality of all memory and register contents would be false.
* The [entry proofs](../verification/InlineHookCore/Isa/Thunks.lean)
  start with a successful extracted `thunk::build`. They use the extracted
  validator's slice comparisons to identify the bytes and reconstruct the
  two 64-bit addresses. The hypotheses require that the returned 80-byte
  array is loaded at its specified address and remains intact across
  scratch register spills, and that execution starts without a fault or
  halt. `intel_built_steps` fetches five instructions, saves R11 below
  the red zone, installs the site pointer in R11 and reaches the dispatcher
  with the original flags. `arm_built_steps` fetches seven instructions,
  saves X16, X17 and X30, loads the site and dispatcher into X16 and X17
  and branches to the dispatcher. Both results include the new stack pointer.
  The Arm validator also checks the tail prefix. The decoder identifies
  its three restore instructions.
  `fast_intel_steps` and `fast_arm_steps` start from a successful extracted
  `thunk::fast`. They reach dispatch in three and four steps respectively
  with the original SP and memory. The fast Intel body starts at 128. The
  fast Arm tail uses BTI at 64 and a branch at 68.
  The inline body is separate from the 80-byte array. The full x86 continuation
  starts at byte 116 and the body at 128. On Arm the tail starts at byte
  64. [Entry composition](../verification/InlineHookCore/Isa/EndToEnd.lean)
  joins the patched transfer and extracted thunk on both architectures.
  Arm uses the extracted branch encoder. Intel requires the loaded E9
  opcode and the resolved rel32 destination.

### Composition assumptions

`IntelPath` and `ArmPath` relate the initial machine state to an abstract
callback return state. Entry, spill and reload traces fetch from the
current memory. The linked external CALL or BL has a supplied displacement.
The proofs check its link, use the specified ABI return PC and frame
relations, and show where each dispatcher branches. Intel requires the
MOVAPS alignment conditions or the full frame location and a nonoverlapping
guard byte. The full dispatch theorem covers the non-nested callback route.
The return wrappers transfer separately to the shared dispatcher.

The body paths restore SP and reach the inline prologue. Override paths
reach the saved return address with the primary result present on arrival
at the stub. The callback contract supplies the selected destination.
The first relocated step is conditional on loading the relocated bytes.
For x86 the theorem uses the decoded canonical output and reports the
pushed link at the end of a relocated CALL. For Arm the extracted
relocator preserves the BL destination with a relocated X30, uses the
original conditional target or relocated fallthrough, and copies words
without a relocation target.

The two probe paths compose entry, dispatch and the continuation with
the relocated NOPs and the original suffix through byte 16. For sequential
Arm instructions, `arm_resume` establishes equality with the original
instruction after the branch back. `arm_conditional_path` takes one step
on the taken path and two on fallthrough. Both return the state produced
by the original B.cond at its own PC.

On Intel, `paired_execution` compares the decoded source with the installed
copy through canonical emission and validation. It allows different
instruction lengths and a supplied boundary map for internal transfers.
The external jump and call path uses the identity map. `intel_resume`
proves equality with sequential source execution at the resume address.
Its `Straight` premise checks the two decodings and offsets at every
instruction, including RIP operands and untaken conditional branches.
The trace must consume the exact original and emitted lengths, the
installed block must survive intervening writes and the final E9 must
resolve to the first untouched byte. The source execution starts with
the state at the prologue after dispatch.

These are conditional results. They do not derive the per-step fetches
from one initial disjoint layout, prove every x86 emission corresponds
to the original stream, or establish complete ABI preservation across
an arbitrary callback and arbitrary multi-instruction prologue.

## Dispatchers

The synchronization test assembles the same source through Rust
`global_asm!`, compares unresolved text byte for byte and checks RELA
offsets, kinds, names and addends. It enumerates all nine functions on each
architecture including the TLS helper, full and fast overrides and both
dedicated return stubs. The tables cover 588 Intel bytes and 180 Arm words. The kernel checks the
decoded schedules, including both x86 save paths. The linker and its
choice of final addresses remain trusted.

The object check reads the hidden TLS symbol, section alignment, extent
and resolver references and compares them with each dispatcher's
`tlsLayout`. The `pt_tls_bound` theorems compute the byte count from
two words and 64 packed frames, plus the x86 guard. The linked program
headers and dynamic symbols are checked separately by `tests/artifacts.sh`.

On x86, `call_alignment` proves that rounding RBP minus 2,696 down to a
64-byte boundary leaves room for the 2,688-byte state area below the
destination at RBP minus eight. The call pushes its link below the area.
`header_setup` executes the register moves, subtraction, mask, CLD and
eight forward zero stores. It checks R12, R14, RBP and the 64 bytes at
offset 512. `guard_release` checks the store through R14. The ABI requires
the dispatcher to preserve these callee-saved registers. Extended state
is opaque and assumes compatible save and restore masks.

Both `override_steps` results execute the synchronized override stubs
from memory, preserving the result present on arrival. The Arm full and
quick prefix proofs establish alignment immediately before the BL slot
under per-instruction fetch hypotheses. Intel integer halves use equality
of the current decoded instruction with the synchronized scan. The integer
halves preserve the vector bank on either side of the external call.
`saved_slice` handles arbitrary byte widths and `extended_roundtrip`
instantiates it for 2,688 bytes, assuming preservation of R12 and the
saved bytes. Establishing all dispatcher fetch and spill hypotheses
from a single initial disjoint memory layout remains open.

The frame proofs track the origin and lane of each saved stack byte.
A partial overwrite or a reload at the wrong offset loses the source register.
The kernel checks byte round trips and preservation outside the write range.
The Arm schedule places x0 through x30 at offsets 0 through 240, NZCV at
248, Q registers at 256 through 752, FPCR at 792 and FPSR at 796.
The original x16 and x17 reside at 768 and 776. The x86 check tracks
push and pop order, red-zone clearance and the opaque extended state
slot. It treats dispatch as a clobber and assumes saved slots survive.
These are symbolic transfer and alignment proofs. They do not yet prove
refinement to every memory write of the byte interpreter. A requested
override changes RAX or X0. Return probes can replace the return address
or LR. Exact preservation requires an unchanged frame and ABI-compliant
callback behavior.

Fast frame checks run over decoded instructions. They check the site or
return sentinel, frame pointer, SP used for PAC, saved argument order, pending return slot,
result replacement, callee-saved registers including the low halves of Arm
V8–V15, and final indirect target. The alignment lemma applies to arbitrary
64-bit incoming stack addresses with the ABI residue. The integer-state results quantify over any dispatcher that
preserves the vector bank. Separate disassembly checks inspect the optimized
archive for FP, SIMD and unexpected external calls. The shared objects have
their local symbols stripped. Callbacks remain the caller's responsibility.

The differential test links static programs at a known address
and supplies their .text sections to the same Lean fetch loops. It compares
selected registers, flags and the observation PC after native or emulated
execution. SP is compared with its expected restored value in Lean.
The tests sample instruction behavior and do not exercise every opcode,
the extended save area or every dispatcher route.

The return SP lemmas recover the caller's entry SP from the full and fast
spill areas. On x86 the return stub starts eight bytes above entry SP.
The saved integer frame therefore needs offsets 248 or 8. Arm uses 800,
128 or 64 bytes for full, fast or integer returns respectively. This also
recovers the modifier for authenticating the caller link.

## Live return probes

[Retention](../verification/InlineHookCore/Verification/Retention.lean)
treats each successful release publication and each acquire observation
as one whole callback value. `entry_only` preserves the caller link,
stack and active count. `upgrade` installs the stub when space remains.
`return_after_update` and `downgrade` restore the saved link, previous
stack and active count with the observed callback, including null.
`return_sites_pinned` proves that any sequence of callback updates and
reclamation attempts preserves the owner of a slot with a positive count.
These statements assume serialized control operations, valid handles,
balanced returns and the caller's quiescence contract. The atomic FFI,
CET query, loader and compiler are outside the extraction.

## Probe stubs, signals and publication

[Probe results](../verification/InlineHookCore/Verification/Probes.lean)
cover 16 bytes with or without ENDBR64 or BTI, no-op execution and the suffix
after a five-byte Intel or four-byte Arm patch. The Intel planner result is
conditional on the consumed length and landing offset. The Arm result assumes
the landing offset. Rust tests check actual acceptance. A universal acceptance
proof through both extracted decoding loops remains open. Single-byte Intel
NOP sequences require quiescence. Live mode requires an aligned eight-byte
instruction or the separate hotpatch contract.

[Interleaving](../verification/InlineHookCore/Verification/Interleaving.lean)
proves preservation of reserved outer slots under nested, normally returning
interruptions at arbitrary action boundaries. A fork drops peers and commutes
with finite hot-path action lists. This abstraction excludes nonlocal exits,
unbounded interruption, stalled callbacks, cold operations and reclamation
of counts inherited from vanished threads.

[Arm ordering](../verification/InlineHookCore/Verification/ArmMemoryModel.lean)
uses release, external reads-from, acquire and external from-read edges.
A reader that observes the release cannot also read the pre-initialization
field under the acyclicity condition. The cache proof assumes aligned atomic
word stores and inner-shareable maintenance. It proves intact old or new
fetches and a fresh fetch after reader synchronization. A writer-local ISB
alone leaves a remote prefetched old instruction possible. These results do
not establish hardware refinement or instantaneous global visibility.

## Extracted core

- A successful registry scan rules out a duplicate at every occupied index.
  Reservation advances the generation by one. Exhaustion fails closed.
  Removal clears the selected slot and preserves the epoch. Missing handles
  are rejected and a reclaimed lifecycle state has no outgoing transitions.
- The 128-byte entry slot and 384-byte body slot are disjoint. Each mapping
  belongs to one site. The allocator uses fixed, non-replacing mappings for
  inter-site exclusion. Accepted holes pass the exact branch predicate.
  On x86 the signed range starts at the next PC, five bytes after the opcode.
  On Arm both addresses must be word aligned and the byte displacement lies
  in [-134217728, 134217728).
- The GOT planner checks the 24-byte symbol stride, name window, load bias,
  pointer alignment and segment containment. The restore plan reverses the
  install pair. The actual atomic exchange remains in the ABI layer.
- A successful x86 plan backs up exactly the validated relocation's consumed
  bytes plus pre-entry padding, within 32 bytes. A live unpadded entry must
  decode to eight bytes. An Arm plan changes one aligned word and uses the
  extracted branch encoder. These statements rely on the decoder's boundaries.

[Proof obligations](../verification/InlineHookCore/Verification/ProofObligations.lean)
import the [generated definitions](../verification/InlineHookCore/Extraction/Funs.lean).
The theorems quantify over arbitrary inputs of the extracted types, with
no test corpus or loop unwinding limit. Most are implications from success.
They do not assert termination, acceptance of every valid encoding or
equivalence to an ISA specification.

- `delta_sound` proves signed fit and exact integer reconstruction for every
  accepted width from 1 through 64.
- Arm relocation requires aligned addresses and copies accepted
  non-PC-relative words unchanged. For the scaled immediate classes it
  preserves bits outside the mask and uses an in-range displacement to the
  original target. Validation preserves the decoded target and all bits
  outside the class mask, including the split ADR and ADRP immediate.
- Every accepted x86 decode consumes 1–15 bytes within its slice. Short
  jumps and conditions expand to five and six bytes. Successful nonempty
  relocation planning reserves five bytes in the 256-byte buffer. Hotpatch
  validation requires five padding bytes, an even PC and a two-byte decode.
- The x86 validator requires positive in-bounds lengths. Its target check
  requires equality to the expected address and exact rel32 reconstruction.
  This does not prove every step of internal target remapping.
- An accepted ELF segment read starts at the address minus the segment
  base and returns exactly the requested length inside the slice. Accepted
  thunk validation requires at least 38 bytes on x86 or 80 on Arm.
- Every depth below 64 reserves the next depth and checked subtraction
  recovers the original depth. All greater or equal depths are rejected.
  Reclamation succeeds exactly for a disabled site, asserted quiescence
  and zero active calls.

[Parsing](../verification/InlineHookCore/Verification/Parsing.lean) adds
ELF read widths, header extent, relocation record arithmetic, load bias
and segment bounds, mapping spans and auxiliary vector pairs. The raw loader adapter, debug formatting and atomic stack wrappers remain
outside extraction. The safe loaded-image search is extracted. New results cover the following extracted paths.

- [Pages](../verification/InlineHookCore/Verification/Pages.lean) proves
  that a successful `layout::pages` result covers the requested bytes and
  lies within every other aligned cover. This implies uniqueness.
- [Landing](../verification/InlineHookCore/Verification/Landing.lean)
  derives an inductive description of the actual iterator prefix. BTI
  preserves the signing state. PACIASP can only change false to true.
  A successful stop excludes both PAC forms and all four BTI words.
- [Registry](../verification/InlineHookCore/Verification/Registry.lean)
  covers arbitrary serialized histories of successful mutations and
  lookups from an empty generation array. A removed generation cannot
  be found or removed again. Occupancy is bounded by 64 and conflicting
  reservations cannot succeed. The conflict key is a target for inline
  requests and a slot address for GOT requests.
- `remap_checked` reconstructs a paired path of whole decoded instructions
  from offset zero to the exact requested internal boundary. Internal
  RIP-relative data references cannot pass this remapping check.

[Loaded](../verification/InlineHookCore/Verification/Loaded.lean) follows
successful `Image::find` calls to a DT_NULL entry in the first 4,096 records
and a matching relocation. Reads fit a supplied segment. The symbol index
is below the supplied limit, its full 24-byte record is readable, the
name offset is in range and the slot is an aligned checked sum. Without
a SysV hash the limit is UINT64_MAX. GNU hash alone does not establish
a precise symbol count. The caller must provide truthful segment slices.

The x86 validator repeats relocation for the claimed source span before
independent decoding. `corruption_rejected` rules out acceptance of an
incorrect length, truncation or any difference inside the emitted prefix
for the same source, addresses and consumed length. It leaves unused array
padding unconstrained. This adds work on installation. `validated_execution`
connects the installed bytes to a step decoded from the canonical block.
`emitted_control` gives branch, call, NOP and RIP-relative effects conditional
on the decoded operation. A general proof that the emitter always chooses
the intended operation and target remains open.

## Release linkage and trusted boundary

Both shipped crates use `no_std`. The core forbids unsafe code. The only
normal Cargo edge is the local core. The ABI panic handler references the
deliberately undefined `ih_unreachable_panic`. Release LTO must eliminate
every reachable path to it for the shared link with `--no-undefined` to
succeed. An archive alone does not resolve references. The tests inspect
the symbol tables and link the archive into real executables using all eight
APIs. This evidence applies to the optimized artifacts, not debug builds,
undefined behavior, hardware faults or user callbacks.

```sh
./tests/run.sh && ./tests/artifacts.sh
./tests/run.sh aarch64 && ./tests/artifacts.sh aarch64
objdump -dr --disassemble=ih_dispatch target/release/libinline_hook.a
aarch64-linux-gnu-objdump -dr --disassemble=ih_dispatch target/aarch64-unknown-linux-gnu/release/libinline_hook.a
readelf --debug-dump=frames target/release/libinline_hook.so
readelf --debug-dump=frames target/aarch64-unknown-linux-gnu/release/libinline_hook.so
```

Both shared objects export exactly the eight functions in
[exports.map](../ffi/exports.map). The artifact checks require only libc
and the platform loader, initial-exec TLS without `__tls_get_addr`, and
GLIBC versions 2.2.5 or 2.14 on x86-64 and 2.17 on AArch64. TLS contains
two words and 64 packed nine-byte frames. The slot index takes one byte
and the unaligned return address takes eight. Arm uses 592 bytes and Intel
adds a guard at offset 592 for a total of 593. Both align to eight bytes.
The late-load test first verifies that the DSO is absent, then loads it
with `GLIBC_TUNABLES` unset and exercises all six mode and hook combinations.

Trusted components include the compiler, linker, kernel, raw mappings,
syscalls, callback ABI, TLS implementation and cache maintenance. The
AArch64 release targets CPUs with FEAT_LSE (Armv8.1-A atomics).
Stable Rust 1.98.1 emits inline LSE instructions with `+lse`. The release
check rejects `getauxval` and out-of-line atomic calls in the integer path.
There is no unwind bridge through generated code or pending returns.
See the [caller contract](bpftime-integration.md).

## Concurrent publication and drain

The CI job builds GenMC 0.16.1 and runs `tests/genmc_hook.c` under RC11.
One controller publishes a heap site through a release store and a GOT
compare-exchange. Two callers can overlap upgrade, downgrade and toggles.
The controller also parks a return at depth 63, checks overflow rollback
and drains after downgrade. Threads must join before reclamation.
The check covers the C11 translation, one slot and these finite histories.
It assumes caller-provided quiescence. It does not check instruction patch
visibility, asynchronous signals or arbitrary Rust executions.
