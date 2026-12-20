# Verification scope

On 2026-12-20 the core passed all **27 Kani harnesses**, the Lean build of
the extracted core and three standalone Lean files. These checks cover different layers. A successful relocation proof
does not establish the semantics of an arbitrary instruction stream or the
safety of changing a running process.

## Production boundary

The 2,849 production lines include 1,470 lines in the safe core (51.60%) and
1,379 outside (48.40%). The latter includes 913 lines of Rust in the ABI
layer, 388 lines of assembly, 22 in the Rust build script and 56 in the C
header. Counts include comments and blank lines and exclude proof harnesses.
This measures the scope of the verification effort. It does not imply a proof
for every line or remove the dependency on compiler and OS behavior.

## Bounded Rust verification

Run from the repository root on Linux x86_64. The measured configuration used
Kani 0.68.0, CBMC 6.11.0 and Rust nightly-2026-08-21. Setup is separate from
verification.

```sh
cargo install --locked kani-verifier --version 0.68.0
cargo kani setup
cargo kani -p inline-hook-core --output-format terse -j 2 -Z unstable-options --cbmc-args --unwindset memcmp.0:33
```

The [CI workflow](../.github/workflows/ci.yml) enumerates the harnesses and
runs the large ELF relocation fixture separately. All 26 remaining harnesses passed with three local workers.
CI uses two workers for the core group. The comparison loop bound of
33 covers the longest 32-byte thunk comparison and its exit test. The ELF
fixture compares a one-byte symbol name and uses a bound of three.
Single-instruction relocation fixtures exit on their first iteration.
Unwinding assertions and default checks stay enabled in both groups.

[Harnesses](../core/src/proofs.rs) call production core functions on Rust MIR
under `cfg(kani)` without replacement implementations.

| Harness | Inputs and checked property |
| --- | --- |
| decoder_bounds | All 16-byte buffers, no panic and accepted length 1–15 |
| displacement_invariant | Any two u64 addresses, accepted signed 32-bit difference reconstructs target |
| rip_load | RIP-relative MOV load with arbitrary disp32 |
| near_call | E8 with arbitrary rel32 |
| near_jump | E9 with arbitrary rel32 |
| near_condition | 0F 80–8F with arbitrary rel32 |
| short_expansion | EB with external rel8 expands to five bytes |
| short_condition | 75 with external rel8 expands to six bytes |
| validator_call | Fixed CALL, arbitrary destination and output displacement, lengths 0–5. Acceptance iff complete and mathematically on target |
| validator_boundaries | Short JNE to self or its interior, arbitrary expanded displacement and declared length. Only the complete six-byte jump to the first boundary passes |
| arm_relocation | All u32 words matching B/BL, B.cond, CBZ/CBNZ, TBZ/TBNZ, literal loads, ADR or ADRP masks and arbitrary PCs. Exact fit and alignment, target equality, unchanged other bits, single-bit corruption rejection |
| landing_pads | Arbitrary three-word prefix. Successful selection skips only BTI forms and at most one PACIASP, records signing and stops before patching a pad |
| elf_bounds | Arbitrary 64-byte header and segment, any read offset and size, arbitrary two-record dynamic input |
| elf_relocations | Six dynamic records selecting RELA or JMPREL, one symbol, two string bytes and one relocation. Both machines, arbitrary table size, symbol index, name offset and slot |
| hotpatch_entry | All five-byte padding and two-byte entry values, alignment, short padding rejection and EB F9 destination |
| x86_thunk | 80-byte construction and validation, arbitrary addresses, site and dispatch literals, indirect RIP slot |
| arm_thunk | Arbitrary addresses, exact branch range and alignment, both literal addresses, tail destination, rejection at 79 bytes |
| return_reservation | Every initial depth 0–64, index, increment, release and overflow rollback |
| lifecycle_retention | Arbitrary encoded state, all events, all counts and both quiescence values. Only disabled, quiescent, zero-active reclamation succeeds |
| registry_reuse | Full 64-slot scan, duplicate rejection, removal, second removal and stale handle after address reuse |
| reservation_limit | All slot indices and generation values, capacity and exhaustion |
| trampoline_slots | Arbitrary indices and page sizes, slot bounds and disjointness |
| branch_range | All PCs and destinations against independent signed rel32 and scaled imm26 tests |
| mapping_window | Checked start, length, page mask, coverage and minimal rounding |
| nearest_page | Successful candidates fit the hole, are page aligned and reachable |
| got_plan | Symbol index and stride, checked bias, eight-byte containment and reversed exchange |
| backup_window | Decoded length, padding, capacity and exact atomic windows |

The x86 relocation fixtures start at 4 GiB and vary the destination over all
u64 values. They exclude internal targets and compare success to the signed
range check, then independently read back the final displacement. The validator
re-decodes both streams using the same decoder. The two validator proofs do
not quantify over all 32-instruction blocks. Differential and mutation tests
extend coverage. The ELF proof exercises one JUMP_SLOT record with either
table tag. It does not exhaust hash layouts, every relocation type or the
million-record production maximum.

Kani reports unsupported constructs during compilation and checks reachability
during verification. No reachable unsupported operation failed this run.
Atomics are sequential here. The stack result is a single-step invariant under
balanced use, excluding concurrent interrupts and actual frame memory. The
retention result checks the policy given the caller's quiescence assertion.

## Lean 4

The 80 theorem declarations include 22 in the original proof module, 33
in [Planning](../verification/InlineHookCore/Verification/Planning.lean)
and 25 standalone results. The first 55 use the imported Rust extraction
and its models. The count includes supporting lemmas.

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

### Reproduction

Use cargo-hax 0.5.1, Charon nightly-2026.12.03, Aeneas build-cfd79c8 and
[Lean 4.36.0](../verification/lean-toolchain). From the repository root run

```sh
./verification/extract.sh
git diff --exit-code -- verification
cd verification
lake build
for file in Bounds Relocation Retention; do lean -DwarningAsError=true "$file.lean"; done
```

CI checks freshness before fetching compiled dependencies, then builds the
proofs and checks for placeholders and new axioms. The theorem dependency
audit reported only `propext`, `Classical.choice` and `Quot.sound`.
The three standalone files below provide additional mathematical results.

- [Relocation](../verification/Relocation.lean) proves field insertion,
  sign extension, unchanged non-immediate bits and reconstruction for
  representable imm26, imm19, imm14 and split imm21 displacements. ADRP works
  in page units and requires an aligned target. The x86 lemmas cover rel32,
  rel8, short expansion and the two-byte pre-entry jump. Addresses use
  64-bit modular arithmetic. The fit predicate includes alignment.
- [Retention](../verification/Retention.lean) proves the reclaim guard,
  gives a zero-count counterexample with callers before increment and after
  decrement, and proves the list of outstanding executions is empty when
  new entries are excluded, all remaining executions are counted and the
  count is zero. It also proves bounded push, overflow rejection and LIFO pop.
- [Bounds](../verification/Bounds.lean) proves byte bounds under checked
  segment and record hypotheses, name termination bounds, and the layout and
  literal addresses of the two thunk formats.

### Extraction boundary

The initial translation exhausted 64 GiB while restructuring x86 decoder
control flow. Omitting `x86::decode` isolated the expansion. Splitting the
prefix, operand, addressing and length stages and evaluating opcode ranges
independently avoids duplicating the remaining decode path at each branch.
Sequential regeneration took 51.4 s locally with peak child RSS of 1,191,916 KiB under
a 3,900,000 KiB virtual memory limit.

The [extraction script](../verification/extract.sh) excludes debug formatting,
the atomic return-stack wrappers, and the loaded-image adapter
that traverses nested borrowed segment tables. The pure reservation policy
and checked segment reader used by these wrappers are extracted. Kani and
execution tests cover the wrappers within the limits described above.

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
