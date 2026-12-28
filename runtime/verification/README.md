# Runtime safety proofs

`BpftimeRuntime/Verification/MasterSafety.lean` assembles the four contracts in
`bpftime_safety_boundaries`. Each field retains the hypotheses of its theorem.
The target is the default x86-64 Linux library build. Tests, other targets and
optional features are outside the extraction.

## Reproduce

Use Lean 4.36.0, cargo-hax 0.5.1 and Rust nightly-2026-11-25 with rustc-dev.
Set `XDG_CACHE_HOME` to the verification cache before installing dependencies.
Run from this directory.

```sh
cargo hax tools install
./extract.sh
python3 check_proofs.py
lake build
```

The shell script uses Charon nightly-2026.12.03 and Aeneas build-cfd79c8.
By default it regenerates under `.lake/` and compares both outputs byte for
byte. Use `./extract.sh --write` to update the checked-in files when Rust
changes. Review changed operands, edges and block numbers before adjusting
any certificates. Lake needs no network dependencies.

## What is checked

* **Values.** `roots.txt` selects definitions in the actual crate.
  `values.py` adapts the generated imports, attributes, scalar notation and
  source paths, and reads the two structure sizes from the compiler layouts.
  The audit finds 22/22 emitted functions, including closure bodies, directly
  in theorem statements. All 46 named definitions, including constants,
  match helpers and dictionaries, are reachable from those statements.
* **Control flow.** `flow.py` lowers all 2,197 local bodies (20,924 blocks)
  including closures, cleanup paths and initializers. Successors come from
  ULLBC. The operation strings retain the disassembly apart from storage
  markers, fake reads, whitespace and qualification of a perf symbol.
  Each body carries a kernel proof of nonempty code and in-bounds edges.
  `Flow.Requires f start target effect prior guard` checks both event names
  and proves every walk from start to target visited prior. A nonzero start
  denotes a particular branch. `Excludes` rules out every such walk.
  `RuntimeOrder.lean` has 147 ordering and 76 exclusion obligations plus
  operand equalities. The regions in the proofs are independently checked
  certificates. There is no trace-length cutoff.
* **Audit.** The root imports all proof modules. The build checks 5,512
  declarations for dependencies outside `propext`, `Classical.choice` and
  `Quot.sound`. There are 54 named theorems in `Verification/` and four in
  `Flow.lean`. Generated equation lemmas and structure projections do not
  count toward function coverage.

## Contracts and limits

**Locks.** A range resets its fuel at construction and consumes one unit per
successful iteration. Under this iterator contract and equal generation
reads without a stripe, every retry prefix has at most 648,567 block steps.
Ordinary acquisitions make at most `max(attempts, 1)` tries (1–255, default
16). A changing stripe can use 16 batches of 16, up to 256 tries with at
most 45 spin hints per delay. The bounds count work within the function,
assuming calls return. Exhaustion reaches the skip increment and returns
`-EBUSY`. Readiness precedes trylock. Owner death transfers a guard to
`then_some` after the consistency call. Failure consumes the guard and its
destructor calls release and unlock. This relies on Rust drop semantics and
pthread behavior. A failed consistency repair can leave the OS mutex
unrecoverable. Reentry selects the default path and normal callback return
clears busy. The lease scan allows arbitrary per-slot success, empty slices
and negative preferences. The final signed cast requires at most 2³¹ slots.
The runtime vCPU array has 1,024.

**Attach.** The generation predicate distinguishes active and inherited
counts. Uprobe scope requires a supported type and positive PID. The paths
here are `pin`, `with_lease` and `scope`. The proofs cover conditional TLS
publication and restoration, decrement, frozen dispatch, slot and ticket
checks, PID and stale-link rejection, withdrawal, rollback and reader checks
before teardown. Unsafe clear and reclaim still require external exclusion
of native readers. These are local order properties. They leave memory
ordering across threads, counter exhaustion and native callback lifetimes
to the caller.

**Shared memory.** A valid slab has an aligned offset, at most 64 locks,
a checked header of 88 + 48 × locks bytes and an in-range payload. The
allocator validates alignment, nonzero bytes and span geometry. On the
split branch the tail store precedes the busy word. Guard release precedes
zeroing. Separate obligations cover entry and slab views, hash slots, trie
nodes and plan sizing. The value proofs cover rounding, per-CPU stride and
width, checked array/queue extents and the doubled ring extent under the
stated page and alignment bounds. Ring results cover power-of-two capacity,
8-byte records, rejection at 2³⁰ bytes, span, end, query and two-lap scan.
Use positive capacity, slack within capacity and representable scan
arithmetic. Available bytes are bounded for ordered, capacity-consistent
snapshots. Flag zero otherwise uses wrapping subtraction.

**C ABI.** The 41 exports have a checked set of direct targets and three
arithmetic assertions (two errno negations and a Boolean offset). The
proofs cover buffer arithmetic, ticket packing and unpacking, guarded slice
construction, program and output checks, handler fallback, registration
and rejected dispatch. Rejection certificates identify the assignment and
unconditional jumps to return. Null and length checks cannot establish the
validity of arbitrary non-null pointers. Callers supply readable strings,
live and suitably aligned objects, writable outputs and valid slice extents.
In particular registration constructs the type slice before enforcing the
64-entry limit. No transitive panic-freedom claim is made for callees.

## Trusted boundary

The compiler, both translations, the lowering scripts and the local
interpretation in `Scalar.lean` and `External.lean` are trusted. Unsigned
values use naturals and signed values use integers in their Rust domains.
The outer option records arithmetic failure. The selected shifts have
constant in-range counts. Atomic loads supply observations, and the value
layer erases the skip counter effect checked in the graph. Walks allow
every branch including unwind. Operand equalities bind guards to the
source, while interpreting branch outcomes, standard library operations,
drop glue and indirect calls uses their stated semantics. The proofs do
not execute MIR, establish pointer provenance or prove crash recovery of
the whole shared segment.
