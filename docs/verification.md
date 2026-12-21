# Verification scope

The Lean 4.36 package contains 186 explicit theorems. This count includes
private supporting lemmas and excludes generated equation theorems.
The safe core has 1,508 of 2,872 production lines (52.51%). The balance is
898 ABI Rust lines, 388 assembly lines, 22 build script lines and 56 header
lines. The full [file counts and measurements](results.md) include comments
and blank lines.

| Group | Count | Counting rule |
| --- | ---: | --- |
| Core and planning | 124 | Verification modules, shared memory and builder validation |
| x86-64 | 21 | X86 modules and Intel thunk results |
| AArch64 | 41 | AArch64 and Arm modules plus Arm thunk results |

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
```

The [package root](../verification/InlineHookCore.lean) imports the generated
files, both external templates and all proof modules. It rejects any
declaration whose transitive dependencies include axioms other than
`propext`, `Classical.choice` and `Quot.sound`. The instruction interpreters
use Std. The extraction retains its pinned translation libraries.

The audit finds 70 of 82 functions in theorem statements and reaches all 82
through dependencies. It counts extracted functions after filtering generated trait,
match and loop helpers. It counts names in theorem types separately from
functions reached through the extracted definitions they reference. It
requires at least 80% direct references and complete transitive reach.
A name can occur only in a hypothesis. These counts measure dependencies,
not total correctness, termination or coverage of individual branches.

## Instructions and control flow

The [instruction files](../verification/InlineHookCore/Isa) implement
byte-addressed little-endian memory, decoding, single steps and repeated
fetch and execution. Unsupported instructions set a fault flag. Memory
accesses assume mapped, ordinary memory. Privilege faults, asynchronous
exceptions and the concurrency of code publication are outside this semantics.

* AArch64 branch relocation connects the extracted function to execution
  for B and BL. For the 19-bit and 14-bit groups, the theorems take
  classification hypotheses and reduce both steps to the same operation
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
  The inline body is separate from the 80-byte array. The x86 continuation
  starts at byte 116 and the body at 128. On Arm the tail starts at byte
  64. Composition through the dispatcher, relocated prologue and continuation
  is still open.

## Dispatchers

The synchronization test assembles the same source through Rust
`global_asm!`, compares unresolved text byte for byte and checks RELA
offsets, kinds, names and addends. It covers ih_return, ih_override and
ih_entry, excluding the preceding TLS helper. The kernel checks the
decoded schedules, including both x86 save paths. The linker and its
choice of final addresses remain trusted.

The frame proofs track the origin of saved registers through typed slots.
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

The differential test links two small static programs at a known address
and supplies their .text sections to the same Lean fetch loops. It compares
selected registers, flags and the observation PC after native or emulated
execution. SP is compared with its expected restored value in Lean.
The tests sample instruction behavior and do not exercise every opcode,
the extended save area or every dispatcher route.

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
and segment bounds, mapping spans and auxiliary vector pairs. The loaded
image adapter, debug formatting and the atomic stack wrappers remain
outside extraction. The earlier 27 bounded checks have only partial
unbounded replacements. In particular, full loaded-image search, all
validator acceptance and corruption cases, landing-pad selection, exact
mapping minimality and the entire registry reuse sequence are open.

## Release linkage and trusted boundary

Both shipped crates use `no_std`. The core forbids unsafe code. The only
normal Cargo edge is the local core. The ABI panic handler references the
deliberately undefined `ih_unreachable_panic`. Release LTO must eliminate
every reachable path to it for the shared link with `--no-undefined` to
succeed. An archive alone does not resolve references. The tests inspect
the symbol tables and link the archive into real executables using all seven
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

Both shared objects export exactly the seven functions in
[exports.map](../ffi/exports.map). The dispatcher calls only the static TLS
accessor and callbacks. The assembly saves 256 bytes including red-zone
clearance on x86 plus up to 15 bytes of alignment. The Rust frame adds 424
bytes plus six pushes (472 bytes). Extended state lives in aligned initial-exec
TLS. Arm64 reserves 32 + 768 bytes and the Rust frame adds 464 bytes.
These figures exclude callback and kernel signal frames. Frame tables show
the x86 CFA at RBP+264 and arm64 CFA at SP+800 with X30 at CFA−560.
Return stubs mark the return address undefined. There is no unwind bridge
through generated code or a pending return.

The trusted boundary includes the raw mappings, loader pointers, syscalls,
cache maintenance, slot publication, TLS and recovery code in
[ffi/src](../ffi/src), both assembly dispatchers, generated entry and
continuation code, the compiler, linker, kernel and host ABI. Cold operations
read procfs and can use multiple 64 KiB buffers. Disabling outlined atomics
avoids an arm64 startup dependency on getauxval. Rust 1.98.1 warns that
this target-feature switch is unstable. No static proof covers fork schedules,
cross-core code visibility, async signal interleavings or external quiescence.
See the [caller contract](bpftime-integration.md) before deployment.
