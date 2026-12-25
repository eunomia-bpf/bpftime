# Verification scope

Lean 4.36 checks both instruction sets and two complementary extractions.

* [Runtime](../verification/InlineHookCore/Runtime.lean) contains Charon control
  flow for the entire Rust library on Linux and macOS, x86-64 and AArch64.
  All 20 Rust source files contribute. Each of the 615 distinct bodies carries
  a kernel-checked proof that its entry exists and all successor indices are
  in bounds. Identical bodies share a definition across targets.
  [Flow](../verification/InlineHookCore/Verification/Flow.lean) permits every
  branch and unwind edge. [RuntimeOrder](../verification/InlineHookCore/Verification/RuntimeOrder.lean)
  proves call ordering on arbitrary paths, including loops, in the actual
  graphs. Statements and operands are recorded as disassembly. This semantics
  tracks control transfers and calls only. It does not interpret the operand
  strings or establish raw-pointer validity, kernel behavior or atomic effects.
* Aeneas gives executable Rust value semantics to the safe functions in
  `src/engine/`. The extraction manifest points at the production module.
  [Quiesce](../verification/InlineHookCore/Verification/Quiesce.lean) derives
  snapshot completeness from distinct live acknowledgements and the kernel
  count, checks slot ownership and drain histories, and proves the cleanup
  and RX error rules. It also checks Linux write and BTI flags, unique status
  selection, VMA association and exact token bytes. These proofs assume
  faithful procfs records, line splitting and numeric conversion.
  The two extractions do not establish an end-to-end refinement of unsafe
  execution to the safe functions.

## Production source budget

Run `./tests/check_format.sh`, `cargo fmt --all -- --check` and
`rustfmt --edition 2021 --check fuzz/input.rs` before `python3 tests/checks/check_lines.py`.
The workspace uses rustfmt defaults (100 columns). CI rejects both `rustfmt.toml`
and `.rustfmt.toml` anywhere in the checkout and rejects rustfmt skip attributes.
The fuzz driver is compiled directly with rustc, so it needs its own format check.

| Tracked production files | Physical lines | SLOC |
| --- | ---: | ---: |
| Safe core (`src/engine/*.rs`) | 2,858 | 2,482 |
| ABI Rust (`src/*.rs`) | 1,792 | 1,552 |
| Assembly and macros (`src/*.S`, `src/dispatch.h`) | 658 | 598 |
| Build script (`build.rs`) | 36 | 34 |
| Public header (`bindings/c/inline_hook.h`) | 86 | 33 |
| Total | 5,430 | 4,699 |
| Safe core share | 52.63% | 52.82% |

CI caps production at **4,700 SLOC** and the FFI at 2,250 SLOC including
assembly, macros and the build script. The safe core must contribute at least
51% of production SLOC including the public header in the denominator.
The Linux signal handshake contributes 289 FFI SLOC. The theorem audit
checks direct references to all 162 extracted value functions.
The strength and hypotheses of each theorem vary.
Physical lines include blank lines and comments. SLOC excludes blank and
comment-only lines (`//` and `/* ... */`). A line with code and a comment counts
once. Braces, attributes, preprocessor directives, assembler directives and
labels count. Both totals use the same production files, including every
tracked file under `src/`. Tests, fuzz inputs and proofs are outside this
budget. The [counter](../tests/checks/check_lines.py) prints the per-file breakdown.

## What the top-level theorem guarantees

[MasterNonDestruction](../verification/InlineHookCore/Verification/MasterNonDestruction.lean)
proves the following statement for an arbitrary history and final state.

```lean
theorem universal_non_destruction (sys : SystemAssumptions) {xs s} (run : Trace sys xs s) :
    NonDestruction sys xs s
```

Induction on the history establishes a postcondition for every transition and
the pin invariant on both sides of it. The same event log determines every
atomic observation, the execution graph and the visible callback values.
CI elaborates a projection for an arbitrary member of the history, inspects
the proof dependencies and checks the package for forbidden declarations.
The only logical dependencies reported for this theorem are `propext`,
`Classical.choice` and `Quot.sound`.

* A successful attach uses the extracted lifecycle plan, registry plan and
  reservation. The registry checks all occupied keys and advances the
  generation. The patch adapters use extracted Intel or Arm output lengths
  and addresses, or an eight-byte pointer slot. Reading the written range
  gives the exact supplied bytes. Every byte outside it stays unchanged,
  including on recovery after a failed permission restore. A rejected
  pre-write attempt leaves host memory and the live handle unchanged.
  The FFI supplies the emitted bytes, valid nonwrapping range, original
  backup and the outcome of protection and pointer exchange operations.
  Fresh mappings, stack spills, TLS and output arguments are separate.
* Generated pages use RW and RX masks. The extracted permission policy
  selects RW for quiescent text changes and restoration. Live text writes
  and restores stay executable under RWX. Failed restoration can prolong
  that exposure until recovery.
  A failed post-write restore retains a disabled handle. The theorem checks
  mask selection. Kernel enforcement of the requested access remains trusted.
* Every install and reclaim step carries a successful extracted preflight
  for its actual window. `Installation.window_safe` rules out overflow and
  overlap with active code on every page touched. Both modes run the same
  preflight on install and reclaim. `IH_LIVE` keeps execute permission (RWX)
  during both writes, while `IH_QUIESCENT` uses RW.
  `BoundaryGuarantees` includes the protection and resource invariants below.
* A non-null leave must pass the extracted `abi::check_leave` on attach and
  callback replacement. With a faithful kernel status query an enabled
  shadow stack rules out that selection. Embedders must keep the status
  consistent across threads. On platforms without the Linux x86 query,
  compatibility of the return mechanism is an external obligation.
* For synchronized instruction observations the public x86lean and LNSym
  subsets give identical final states on every successful stream. The
  dispatch results cover the checked full and fast frame routes, live
  register sets, alignment under the ABI preconditions and TLS size.
  Object checks connect the shared instructions and TLS to the two binary
  formats. They do not verify every operating system helper or linker step.
* The extracted loaded-image search can return a slot only with bounded
  dynamic metadata and a resolution witness. Absence of the required
  witness excludes success. This leaves the raw pointer adapter and
  arbitrary malformed host memory outside the proof.

## Publication, instruction fetch and nesting

[WeakMemory](../verification/InlineHookCore/Verification/WeakMemory.lean)
describes a retained slot across successive generations, with an unbounded
number of callers and finite traces of arbitrary length. Attach prepares
the code page, publishes the site with release ordering, writes the window,
then publishes enabled or disabled state. Dispatch acquires the guard and
enabled flag, reads TLS depth and increments the active count. Entry and
callback, reservation, normal return, toggles, disable and reclaim can be
interleaved at transition boundaries. A return acquires the site and the
current leave pointer, including a switch to null, before dropping its pin.
Signals use the balanced-interruption relation. Fork projects the surviving
thread and preserves inherited pins.

The log uses separate input and output values for read-modify-write events.
Each location has an initial write. Program order follows thread-local
timestamps. Coherence orders modifications of the same cell. Reads and
synchronized fetches select the latest preceding write. The graph proof
derives uniqueness, indivisibility, acyclic order and the RC11 and Arm
constraints defined in this package. It also derives release sources for
every acquire load of the site, enabled flag, leave pointer and active
count. A successful reclaim identifies the release that supplied zero,
including a release decrement. No graph laws
are fields of `SystemAssumptions`.

This is a linearized operational semantics. Some multi-instruction paths
form one transition, including the successful CAS and its frame update.
Retry stuttering, arbitrary stale reads, mixed sizes, speculation, every
cross-site interleaving and compiler lowering are outside the refinement.
The result is one direction from these traces to the stated graph fragments.
It does not show that every RC11 or Arm execution of the binary is such a
trace. The separate live-window result allows old or new whole-window
observations under its explicit atomic fetch and propagation premises.

On Linux AArch64, the extracted CTR_EL0 calculation supplies separate data
and instruction strides. For every byte in the half-open range the loop
induction finds an aligned covering address in each walk. The log orders
all DC CVAU events before DSB ISH, then all IC IVAU events before DSB ISH
and ISB. The proof locates the write and final synchronization event in the
same log and constructs the instruction-cache edge. The ABI supplies valid
positive line sizes, a nonwrapping final increment, correct alignment by
masking and inner-shareable maintenance. Darwin uses the range contract of
`sys_icache_invalidate`. Remote Arm executors need context synchronization.

On Linux x86-64 the writer executes MFENCE followed by CPUID, saving RBX.
A writer-local barrier cannot serialize another core. Following the
[Intel SDM, Handling Self- and Cross-Modifying Code](https://cdrdv2-public.intel.com/835754/253668-sdm-vol-3a.pdf#page=289),
an executing CPU must observe completion through synchronization and execute
a serializing instruction before relying on the new instruction stream,
or restart under a quiescence protocol providing that guarantee. The
lockless paths require a safe old path. The Linux cooperative fallback
restarts parked threads via signal return after the writer flushes text. The
[Arm ordering example](../verification/InlineHookCore/Verification/ArmMemoryModel.lean)
likewise exhibits an old prefetched instruction without reader synchronization.

`SystemAssumptions` specifies synchronized CPU fetch, faithful kernel
shadow-stack status, normal ABI callbacks preserving protected host bytes
and the exclusion of uncounted executions at reclamation. Serialized
control, valid loader slices, the libc or libSystem ABI, instruction and
system-call semantics, FFI fidelity, extraction and the compiler,
assembler and linker remain trusted. These assumptions and the explicit
transition premises are distinct from the Lean kernel dependency audit.

## Public instruction rules

[PublicRules](../verification/InlineHookCore/Isa/PublicRules.lean) embeds
Apache-2.0 definitions from pinned x86lean and LNSym sources. CI checks
33 excerpts and 17 source file digests in [the source check](../tests/checks/public_isa.py).
It compares constructor signatures against x86lean syntax and the order and bit
width of eight Arm records against the LNSym decoder. The x86 subset uses
64-bit registers with high-byte selection disabled. The effective addresses
in this subset use RIP or a base register with a displacement.
See [the license](../verification/Apache-2.0.txt) and [rebuild inputs](reproducibility.md).
The adapters supply types, operands, flat memory, registers, flags and
fault representation. These are part of the trusted boundary.
[PublicIsaRefinement](../verification/InlineHookCore/Isa/PublicIsaRefinement.lean)
compares state transitions on arbitrary operands and states in these domains.
The two `stream` theorems follow instruction fetches from the changing PC and
memory for any number of steps. The public interpreters return no result for
unsupported operations. A successful run establishes equality of the final
states without caller-supplied decode or instruction-equivalence proofs.
The public interpreters accept a subset of the Rust relocation language.
The Intel entry proofs start from successful extracted builds, loaded bytes
and a canonical destination. They compare the complete fast and full entry
states with three and five x86lean instructions respectively. The Arm
branch proof covers both input and emitted words of extracted B/BL relocations.

| Domain | Compared semantics | Conditions |
| --- | --- | --- |
| Intel control | Jcc, direct, register and RIP-indirect JMP/CALL, RET, NOP | Canonical targets, normalized offsets, near RET without extra pop |
| Intel data | 64-bit register and immediate MOV, RIP MOV and LEA, register PUSH/POP, ADD/SUB immediate and arithmetic flags | Ordinary mapped memory, register-width operands |
| Arm control | B/BL, B.cond, RET, NOP | RET uses a general register below 31 |
| Arm data | MOV via ORR, MOVZ/MOVK, ADD/SUB SP, ADR/ADRP, LDR/STR and LDP/STP | 64-bit data, aligned SP, normalized offsets, no writeback, legal register combinations |

The [pinned LNSym rule](https://github.com/leanprover/LNSym/blob/9dbef107d4ffc5d1e9b0816c5b3f70d97c4de57e/Arm/Insts/BR/Uncond_branch_reg.lean#L21-L30)
accepts RET only. `upstream_br_unimplemented` proves its error on BR.
`br_agrees` proves the PC and register effects of the
[Arm BR rule](https://www.scs.stanford.edu/~zyedidia/arm64/br.html)
for every encoded Rn. The state omits BTYPE and guarded-page checks.
[RET](https://www.scs.stanford.edu/~zyedidia/arm64/ret.html) has a different
branch type and can consume a guarded control stack record. It cannot replace
the thunk's indirect jump. The pinned decoder also lacks literal LDR and the
hint rule accepts only NOP. The local Arm entry proof covers the literal
loads and assumes successful BTI landing. Extension
boundaries include XSAVE64/XRSTOR64 masks and layout, FS-based TLS,
ENDBR64 and CET enforcement, PACIASP/AUTIASP keys and authentication,
BTI landing enforcement and DC CVAU/IC IVAU/ISB effects. The local proofs
treat save state as opaque, assume suitable TLS and landing behavior,
and separate cache ordering from the instruction interpreter. There is
no whole-ISA equivalence claim for either upstream package.

### Intel length and relocation audit

| Rust path | Treatment and remaining limits |
| --- | --- |
| Prefixes | Reject LOCK even on valid atomic instructions, repeated groups (including F2/F3 or two segment overrides), repeated or misplaced REX, and 66/F2/F3/REX before VEX or EVEX. The length limit is 15 bytes per instruction. Mandatory SIMD prefixes are only partially checked. |
| Map 0 | Reject register-source LEA, nonzero extensions on 8F/C6/C7 (including XBEGIN), FE above /1, FF /7 and register FF /5. The allowlist spans ALU, immediate groups, MOV, LEA, stack, string, flag, shift and control instructions. The interpreter covers a subset. The interpreter can execute FF /2. The Rust decoder rejects FF /2 and /3 before relocation and retains terminal handling for /4 and /5. |
| 0F, 0F38, 0F3A | Reject 0F 1F outside /0, 0F 78/79 and unlisted maps and opcodes. The Rust tables include system, conditional, bit, scalar and vector operations. Only the explicitly decoded operations have local step semantics. |
| VEX2, VEX3, EVEX | Rust checks map and selected field restrictions. C5 F8 77 and C5 FC 77 clear the specified upper or full vector fields in the standard extended state. General SIMD and system behavior remains outside the proof. |
| ModRM, SIB and displacements | RIP-relative references require target reconstruction. EIP-relative forms with address override are rejected. The paired proof requires matching decodes and a boundary map for internal control transfers. |
| Emission and validation | Short branches expand, matching relative classes are re-decoded and the canonical emitted prefix is checked. This does not establish complete decoder agreement. |

`stack_sub_decode` and `vzeroupper_decode` cover the previously missing
48 83 EC 20 and C5 F8 77 forms with arbitrary trailing bytes. The
`verbatim` theorem proves whole-state equality except RIP for arbitrary
ready states and copies classified by `plainCopy`. The Rust relative
classification alone is insufficient. In 90 90 90 FF D0 the last two bytes
encode CALL RAX. The old decoder accepted a verbatim copy. The relocated
instruction would push a different return word, as shown by
`copied_call_differs`. The decoder now rejects this window.
`reject_indirect_call` proves rejection by the extracted addressing step
for any successfully read ModRM with the two high register bits equal to
01. `rank_capacity` bounds the shared near-page candidate count.
The dispatcher byte comparison covers Linux ELF and Darwin Mach-O.
The extracted Intel decoder and the local ISA decoder both exclude 0x91.
The UDF rejection theorem covers all 65,536 immediate values on aligned
AArch64 relocation requests. These exclusions do not extend the instruction
semantics to the full ISA.

`reject_lock` excludes F0 90 and every other leading LOCK. The extracted
decoder proofs also cover repeated 66 and both unprefixed FF call groups
for all ModR/M values. `reject_first` lifts decoder failure to nonempty
relocations. `reject_call_window` follows three NOPs through layout before
the rejected CALL. `accepted_nop` connects the extracted length, local
decode and public transition. Full decoder inclusion remains open. For
example, Rust accepts 91 (XCHG EAX, ECX) while the local decoder returns
invalid. On Arm the relocation fallback copies many unclassified words
unchanged. Public execution checks do not gate runtime acceptance.

## Execution checks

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
Run `python3 tests/checks/isa_diff.py aarch64` on Arm Linux for native execution.

### Independent branch vectors

[The branch check](../tests/checks/isa_spec.py) verifies SHA-256 digests before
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

Miri is a concrete Rust UB check. It uses nightly-2026-11-25 for the core tests including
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

Use cargo-hax 0.5.1 with the pinned Aeneas backend. The value extraction
runs sequentially with a 3,900,000 KiB virtual memory limit. Install the
four Rust targets for nightly-2026-11-25 as in [CI](../.github/workflows/ci.yml).

```sh
python3 tests/checks/check_proofs.py
python3 tests/checks/public_isa.py
./verification/extract.sh
git diff --exit-code -- verification
(cd verification && lake build && lake build isa-check)
python3 tests/checks/check_asm_proof_sync.py x86_64
python3 tests/checks/check_asm_proof_sync.py aarch64
python3 tests/checks/isa_diff.py
python3 tests/checks/isa_spec.py
```

[The source gate](../tests/checks/check_proofs.py) scans the Lean package recursively
before dependency installation. It skips line comments and nested block
comments, including documentation. The separate dependency audit in the
[package root](../verification/InlineHookCore.lean) covers the generated
files, both external templates and all proof modules. It rejects any
declaration whose transitive dependencies include axioms other than
`propext`, `Classical.choice` and `Quot.sound`. The instruction interpreters
use Std. The extraction retains its pinned translation libraries.

The audit finds all 160 value functions in theorem statements and reaches all 160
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
offsets, kinds, names and addends on ELF. The ELF objects contain 14 Intel and ten Arm
functions, including the bridge that passes the callee-saved carrier to fast
dispatch. The ELF tables cover 649 Intel bytes and 186 Arm words. The
Mach-O comparison covers 599 Intel bytes and 185 Arm words. It reads
the text and thread-local storage sections directly on Linux and macOS. The kernel checks the
decoded schedules, including both x86 save paths. The linker and its
choice of final addresses remain trusted.

The object check reads the hidden TLS symbol, section alignment, extent
and resolver references and compares them with each dispatcher's
`tlsLayout`. The `pt_tls_bound` theorems compute the byte count from
two words, four parallel arrays and an aligned guard field. The linked program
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
proves that an accepted extracted `reserve_step` increments only below 23
and `release_step` recovers the previous depth. A full stack leaves the
original link in place. The extracted frame save and owning top read
recover the same site, SP, carrier and caller PC after wrapping bias
correction. The saved lane is represented by a snapshot. Preservation
of that lane by raw TLS and assembly accesses remains an ABI obligation.

The FFI uses AcqRel CAS with Acquire retry for both steps, AcqRel guard
exchange and Release reset. The active increment is AcqRel. A Release
decrement pairs with the Acquire reclaim observation under external
quiescence. The graph tracks successful RMWs at their linearization
points. Each pin retains the published owner through callback changes.
The extracted reclaim decision and zero active observation imply the pin
list is empty. A caller must also exclude threads before increment, after
decrement, or holding old executable addresses. A zero count alone is
insufficient.

## Probe stubs, signals and publication

[Probe results](../verification/InlineHookCore/Verification/Probes.lean)
cover 16 bytes with or without ENDBR64 or BTI, no-op execution and the suffix
after a five-byte Intel or four-byte Arm patch. The Intel planner result is
conditional on the consumed length and landing offset. The Arm result assumes
the landing offset. Rust tests check actual acceptance. A universal acceptance
proof through both extracted decoding loops remains open. Single-byte Intel
NOP sequences require quiescence. Linux can establish it during live
publication. Atomic Intel windows contain one 5–8 byte instruction in
an aligned qword. Hotpatch padding has a separate contract.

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
- Every depth below 23 reserves the next depth and checked subtraction
  recovers the original depth. All greater or equal depths are rejected.
  Reclamation succeeds exactly for a disabled site, asserted quiescence
  and zero active calls.

[Parsing](../verification/InlineHookCore/Verification/Parsing.lean) adds
ELF read widths, header extent, relocation record arithmetic, load bias
and segment bounds, mapping spans and auxiliary vector pairs. Extraction includes both stack update functions. The FFI executes the
atomic retries and supplies raw loader slices. Debug formatting is excluded. The safe loaded-image search is extracted. New results cover the following extracted paths.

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

Both ABI packages compile the same `no_std` sources in `src/` with no
external runtime dependencies. The engine module forbids unsafe code. Direct Rust
consumers supply the panic handler and control final link settings. The
following checks cover the standalone C libraries. Their panic handler references the
deliberately undefined `ih_unreachable_panic`. Release LTO must eliminate
every reachable path to it for the shared link with `--no-undefined` to
succeed. An archive alone does not resolve references. The tests inspect
the symbol tables and link the archive into real executables using all ten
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

Both shared objects export exactly the ten functions in
[exports.map](../bindings/c/exports.map). The artifact checks require only libc
and the platform loader, initial-exec TLS without `__tls_get_addr`, and
GLIBC versions 2.2.5 or 2.14 on x86-64 and 2.17 on AArch64. TLS contains
a guard and depth at offsets 0 and 8. A common 592-byte layout on both
architectures places 22 return PCs at 16, `u16` site indices at 192, the save
guard at 236, predecessor registers at 240 (`+224` from the return base) and
saved SPs at 416, supporting up to 1,024 retained sites.
Rust checks these layout relationships at compile time.
CI caps ELF `PT_TLS.p_memsz` and Mach-O `__thread_bss` at 600 bytes.
With `GLIBC_TUNABLES` unset, the late-load test loads a separate DSO
requiring 1,000 bytes of initial-exec TLS before loading the hook library
and exercising all six mode and hook combinations.

Trusted components include the compiler, linker, kernel, raw mappings,
syscalls, callback ABI, TLS implementation and cache maintenance. The
AArch64 release targets CPUs with FEAT_LSE (Armv8.1-A atomics).
Stable Rust 1.98.1 emits inline LSE instructions with `+lse`. The release
check rejects `getauxval` and out-of-line atomic calls in the integer path.
## Unwinding and operating system contracts

A pending return carries a TLS pointer in R15 or X28. By default the installed
PC is four bytes inside its stub. The ELF CIE marks a signal frame so that
phase two can distinguish the synthetic frame from the caller at the
same CFA. The initial CFA is SP+0. DWARF expressions load the call-site
PC at carrier+0 and the previous carrier at +224. The saved PC is one
byte before the return address, selecting the protected call range.
Normal returns add the byte back. On Linux x86-64, libunwind.so.8
requires ordinary CFI because it resumes a signal frame as a kernel
signal context. If both weak exception symbols resolve to its provider,
the dispatcher uses an unbiased PC and the adjacent ordinary FDE.
This selection adds no required shared library. The assembly check
inspects all 24 FDE ranges and compares initial rules on all three
return stubs and their Intel alternatives against the Lean rows. Mach-O checks cover text, TLS, `__TEXT,__eh_frame` DWARF CIE/FDE unwind rows, and
`__LD,__compact_unwind` DWARF mode flags on both `x86_64-apple-darwin` and
`aarch64-apple-darwin`, synced against `darwinUnwindRow` and `darwinCompactUnwindMode`
in Lean 4. Native macOS CI (`tests/c/macos_unwind.cpp`) exercises C++ exception
unwinding (shallow and deep recursion exceeding TLS depth) and `setjmp`/`longjmp`
across all three ABI modes (`Full`, `IH_FAST_ABI`, `IH_INT_ONLY`).
Edge assembly stubs (`ih_tls_address`, `ih_bridge`, `ih_return_offset`,
`ih_plain_*_return`) and the Mach-O dispatcher decomposition (`darwinCode`) are
verified in `X86Dispatcher` and `AArch64Dispatcher`.
`check_asm_proof_sync.py` compares the assembled dispatcher bytes and unwind
records. The OS adapters enforce a separate typed interface.

### Protection and shared resources

`OS.verified_protect` unfolds the extracted `VerifiedProtect::new`.
For every successful request it proves nonempty input, checked rounding,
representable endpoints, and matching accessor values. `minimal_pages`
identifies the smallest aligned cover. If the new mask omits execute,
every PC in the supplied half-open execution range lies outside that
cover. This includes partial overlap at either end. `VM_PROT_COPY`
preserves the execute bit. `OS.page_disjoint` proves the corresponding
preflight result for an RW request.

Linux bounds the writable interval by the linker symbols for `vh_patch`.
The release build inlines the raw protection calls and cache maintenance
into the patch routine. Darwin uses the entire linked `__TEXT,__text`
section. Static clients should place hook targets in a separate executable
section on isolated pages. Rounding the target outwards includes every
page it shares with the execution range. Darwin resolves the three VM
and cache routines before changing permissions and checks their containing
regions before removing execute. Both backends require a sealed request
at the protection boundary. Tests check for refusal before decoding,
a cleared output handle, unchanged bytes, and subsequent normal operation.

`OS.boundary_trace` preserves executable critical PCs, readable and
unchanged protected slots, the saved signal mask, and exclusive ownership
of a temporary close-on-exec descriptor. Closing that descriptor and
restoring the mask recover the host views. `OS.exchange_disjoint`
excludes executable critical PCs from writable slot exchanges.
`OS.relro_restored` establishes read-only access at the slot after a
successful restore. The proof assumes serialized control, caller ownership
of replacement slots, accurate page size and linker bounds, stable symbol
resolution, and the specified syscall effects. It does not establish
progress of a failed kernel restore or binary refinement of the adapter.

[Boundary proofs](../verification/InlineHookCore/Verification/Boundary.lean)
cover SP pruning, register masks, permission and slot decisions, syscall
numbers and argument order. A strictly lower saved SP is bypassed on
entry. Equal SP retains a tail call with the same carrier. A normal
return discards intervening records until it reaches its owner. A bypass
drops its active reference without calling leave. Cleanup requires a
subsequent dispatch on the same downward-growing stack. A thread exiting
before cleanup can pin a site. Raw callbacks must return normally.
Unwinding inside generated relocation code is outside the contract.

Linux uses RAX or X8 for the syscall number and RAX or X0 for the result.
The object checks reject imports of heap allocation and errno accessors.
The raw syscall proof assumes kernel writes stay within supplied ranges
disjoint from host allocator state and errno. Linux procfs reads use
O_CLOEXEC and bounded 1 KiB stack buffers (a 512-byte read chunk and a
512-byte line prefix) without temporary mappings. Kernel behavior, loader pointer validity and
system-library internals remain trusted.
Quiescent text writes and fresh code use RW then RX. Live installation and
its restoration explicitly require transient RWX. On x86-64, aligned 5–8 byte single-instruction
windows publish via one hardware-atomic qword store (`AtomicSafe`, zero caller
quiescence obligation). For Linux cooperative publication on either ISA,
`CompleteSnapshot` requires exactly one saved PC per live thread other than
writer 0. The IDs must match the kernel's live-thread set for that generation,
and the parked case requires a nonempty snapshot. `LiveSafe` establishes a
masked writer and, for each live sibling, a matching parked PC outside the
half-open window via the extracted `pc_disjoint` predicate. The proof assumes
accurate kernel observations, continued parking through the flush, the signal
frame ABI, signal delivery, futex behavior and synchronization on signal
return. It does not verify the raw syscall implementation. The caller
excludes foreign `CLONE_VM` executors and suspended signal or fiber
continuations inside the patch window (`noForeignExecutor` and
`noSuspendedPatchPC`). A failed restore after publication
retains a disabled handle. Restoration of an already exchanged RELRO
slot can be retried. Darwin first requests ordinary permissions, then
tries VM_PROT_COPY for a denied write and checks the resulting mapping.
Darwin ih_got_find returns ENOTSUP (-95) for valid arguments and clears
the output. Supply an embedding-resolved unsigned slot for ih_got_attach.

Run `tests/langs/run_all.sh` on Linux for C, C++, Rust, Go, Python, Node
and OpenJDK across all three modes. C tests include a 16 KiB pthread,
a thread-local protection denial and a synthetic cyclic loader list.
C++ and Rust exercise exceptions from the observed function with and
without pending return callbacks. The other runtimes observe libc through
a private slot. The AArch64 runner repeats the C++ checks under QEMU.
See the [caller contract](bpftime-integration.md).
