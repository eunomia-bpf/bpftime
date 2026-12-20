# Verification scope

On 2026-12-20 the core passed all **18 Kani harnesses** and all three Lean
files. These checks cover different layers. A successful relocation proof
does not establish the semantics of an arbitrary instruction stream or the
safety of changing a running process.

## Bounded Rust verification

Run from the repository root on Linux x86_64. The measured configuration used
Kani 0.68.0, CBMC 6.11.0 and Rust nightly-2026-08-21. Setup is separate from
verification.

```sh
cargo install --locked kani-verifier --version 0.68.0
cargo kani setup
ulimit -v 12500000
time cargo kani -p inline-hook-core --output-format terse -j 4 -Z unstable-options --cbmc-args --unwindset memcmp.0:17
```

The run took **318.892 s wall time**, 1013.976 s user and 47.450 s system.
Jobs overlap. CI omits `-j 4` for lower peak memory. The command sets a
separate bound for the byte comparison loop so it can compare a 16-byte
prefix plus its exit test. The short instruction loops have smaller bounds.
Unwinding assertions and default checks stay enabled. A smaller global
comparison bound failed unwinding in the header and x86 thunk checks.

[Harnesses](../core/src/proofs.rs) call production core functions on Rust MIR
under `cfg(kani)` without replacement implementations. Times below are seconds
reported for the passing run.

| Harness | Seconds | Inputs and checked property |
| --- | ---: | --- |
| decoder_bounds | 39.738 | All 16-byte buffers, no panic and accepted length 1–15 |
| displacement_invariant | 0.1405359 | Any two u64 addresses, accepted signed 32-bit difference reconstructs target |
| rip_load | 29.471281 | RIP-relative MOV load with arbitrary disp32 |
| near_call | 40.335995 | E8 with arbitrary rel32 |
| near_jump | 28.973564 | E9 with arbitrary rel32 |
| near_condition | 70.822914 | 0F 80–8F with arbitrary rel32 |
| short_expansion | 54.239445 | EB and 75 with external rel8, expanded to five and six bytes |
| validator_call | 154.60756 | Fixed CALL, arbitrary destination and output displacement, lengths 0–5. Acceptance iff complete and mathematically on target |
| validator_boundaries | 159.05286 | Short JNE to self or its interior, arbitrary expanded displacement and declared length. Only the complete six-byte jump to the first boundary passes |
| arm_relocation | 11.129993 | All u32 words matching B/BL, B.cond, CBZ/CBNZ, TBZ/TBNZ, literal loads, ADR or ADRP masks and arbitrary PCs. Exact fit and alignment, target equality, unchanged other bits, single-bit corruption rejection |
| landing_pads | 0.77134025 | Arbitrary three-word prefix. Successful selection skips only BTI forms and at most one PACIASP, records signing and stops before patching a pad |
| elf_bounds | 57.95547 | Arbitrary 64-byte header and segment, any read offset and size, arbitrary two-record dynamic input |
| elf_relocations | 262.81876 | Six dynamic records selecting RELA or JMPREL, one symbol, two string bytes and one relocation. Both machines, arbitrary table size, symbol index, name offset and slot |
| hotpatch_entry | 3.3735232 | All five-byte padding and two-byte entry values, alignment, short padding rejection and EB F9 destination |
| x86_thunk | 104.187805 | 80-byte construction and validation, arbitrary addresses, site and dispatch literals, indirect RIP slot |
| arm_thunk | 12.969726 | Arbitrary addresses, exact branch range and alignment, both literal addresses, tail destination, rejection at 79 bytes |
| return_reservation | 0.17902973 | Every initial depth 0–64, index, increment, release and overflow rollback |
| lifecycle_retention | 0.30546254 | Arbitrary encoded state, all events, all counts and both quiescence values. Only disabled, quiescent, zero-active reclamation succeeds |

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

Use the version in [lean-toolchain](../verification/lean-toolchain), Lean 4.37.1.
The checks ran in **0.910 s** with no warnings, placeholders or new axioms.

```sh
time (
  if grep -wE 'sorry|admit|axiom' verification/*.lean; then exit 1; fi
  for file in verification/*.lean; do lean -DwarningAsError=true "$file" || exit 1; done
)
```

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

These are handwritten specifications. From the core directory,
`cargo hax into -v --output-dir "$OUT" lean` with hax 0.5.1 selected Charon
nightly-2026.12.03 and Aeneas build-cfd79c8. Translation exceeded 64 GiB
resident memory before producing an intermediate file and was stopped.
A retry with a 6,000,000 KiB virtual memory limit failed allocation and exited
101. The standalone package lacked the legacy backend. No extracted-code
equivalence is claimed.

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
