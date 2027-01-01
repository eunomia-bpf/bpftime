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
lake build
```

The shell script uses Charon nightly-2026.12.03 and Aeneas build-cfd79c8.
Generated `BpftimeRuntime/Runtime.lean` and `BpftimeRuntime/Extraction/*.lean`
are gitignored rather than checked into the repository; `./extract.sh` generates
them fresh from the current Rust sources before `lake build` verifies all proofs
against that exact extraction. Review changed operands, edges and block numbers
when updating proofs after Rust changes. Lake needs no network dependencies.

## What is checked

* **Values.** `roots.txt` selects definitions in the actual crate.
  `values.py` adapts the generated imports, attributes, scalar notation and
  source paths, and reads the sizes of `Slab`, `RawLock` and `Insn` from
  the compiler layouts.
  The audit finds 23/23 emitted functions, including closure bodies, directly
  in theorem statements. All 46 named definitions, including constants,
  match helpers and dictionaries, are reachable from those statements.
* **Control flow.** `flow.py` lowers all 2,343 local bodies (22,153 blocks)
  including closures, cleanup paths and initializers. Each successor set must
  match the targets in the printed terminator. The operation strings
  retain the disassembly apart from storage markers, fake reads,
  whitespace and qualification of a perf symbol.
  Each body carries a kernel proof of nonempty code and in-bounds edges.
  `Flow.Requires` checks the guard and target events, verifies a witness
  path and proves every walk to the target visits the guard first. A
  nonzero start selects a branch. `Excludes` checks the target event and
  rules out all walks from the selected start. The kernel checks the
  regions without a trace-length cutoff. `RuntimeOrder.lean` has 243
  ordering obligations, 98 exclusions and 519 operand equalities.
  `Retry.lean` adds two ordering obligations and four operand equalities
  for owner death. `Exports.lean` checks 18 operand equalities, including
  seven for link encoding. The totals are 245 ordering obligations,
  98 exclusions and 541 operand equalities.
* **Audit.** The build checks 5,863 declarations. It rejects axiom and
  opaque declarations in the imported proof modules and permits only
  `propext`, `Classical.choice` and `Quot.sound` as axiom dependencies.
  There are 64 named theorems in `Verification/` and five in `Flow.lean`.
  Generated equation lemmas and structure projections do not count
  toward function coverage.

## Contracts and limits

**Locks.** `RuntimeOrder` binds `call_attempts` (`16` vs `65,536`),
`acquire_for_call`, `acquire_stripe`, and `retry`'s `batch_limit` and `Range`
construction in MIR. Under the `RangeSemantics` iterator contract (each range
resets its fuel at construction and consumes one unit per iteration),
`bounded_retry` proves that for any batch size `batch` in `1..=65,536`, the
outer limit `min(65536 / batch, 16)` keeps total inner attempts within 65,536.
Helper and other non-syscall acquisitions select `batch = 16`; syscall-origin
hash, LRU, LPM, queue and segment control paths select `batch = 65,536`, hence
one outer batch. Stripe delays use `attempt × 3` only for the first 16 attempts
(at most 45 hints), then one `spin_loop()` per attempt; non-stripe delays are
at most one hint throughout. The global proof uses 45 as a conservative
per-delay bound and gives at most 165,806,964 block steps, assuming calls
return. Exhaustion reaches the skip increment and returns `-EBUSY`. These
bounds apply to cross-process SHM `retry` only.

During initialization, a failed process-sharing request leaves `ok` false
on the direct edge from block 7 to 10. Excluding the inconsistent next
step to 11 proves that every path to mutex initialization calls
`pthread_mutexattr_setrobust` first. Destruction checks readiness and
clears the state only after successful destruction. `take_if` tests
availability before acquisition and filters the result by testing again.

Readiness precedes trylock. On owner death, block 6 moves the guard into
`bool::then_some` after `pthread_mutex_consistent`. The result contains the
guard exactly when the consistency call returns zero. On failure, Rust
move and drop semantics govern destruction of the consumed argument.
Block 7 checks a moved-from local and does no work.
`LockOrder` checks the separate path from
`ShmLockGuard::drop` through `release` to `pthread_mutex_unlock`. Failed
repair can leave the OS mutex unrecoverable.

`sys::lock::{wait_while, init_once}` are bounded process-private futex
primitives (1 ms relative slices with a hard slice cap); `sys::lock::lock`
is removed. The proofs check recursive entry and publication order. After
setup returns, `init_once` calls `compare_exchange` to publish the result,
then calls `wake` unconditionally, even if the exchange fails.
If setup unwinds, `init_once` leaves the busy value in place. The busy
reset in `try_with` and TLS restoration in `run_link` cover normal return.
The workspace uses `panic = "abort"` for development and release builds.

The lease scan allows arbitrary per-slot success, empty slices
and negative preferences. The final signed cast requires at most 2³¹ slots.
The runtime vCPU array has 1,024.

**Attach.** The generation predicate distinguishes active and inherited
counts. Uprobe scope requires a supported type and positive PID. The paths
here are `pin`, `with_lease` and `scope`. The proofs cover conditional TLS
publication and restoration, decrement, frozen dispatch, slot and ticket
checks, PID and stale-link rejection, withdrawal, rollback and reader checks
before teardown. Device attachment selects a non-null pointer and zero
count for missing code before constructing the instruction slice.
On detach failure the release store writes the pointer
returned by the withdrawal swap back to the same slot. Unsafe clear and
reclaim still require external exclusion of native readers. The caller
remains responsible for memory ordering across threads, counter exhaustion
and native callback lifetimes.

**Shared memory.** A valid slab has an aligned offset, at most 64 locks,
a checked header of 88 + 48 × locks bytes and an in-range payload. The
allocator validates alignment, nonzero bytes and span geometry. On the
split branch the tail store precedes the busy word. Guard release precedes
the arena slice check and `sys::atomic::ShmSlice::clear`. The proofs bind
the zero defaults for the 8-, 4-, 2- and 1-byte atomic stores.
`shm::segment` uses `and_then` for handler lookup and `filter` for slab
validation. The filter keeps exactly the view accepted by `Slab::valid`.
Separate obligations cover hash slots, trie nodes and plan sizing.
`prog::instruction_bytes` succeeds exactly when the address is nonzero,
`count × 8` is below 2⁶³ and `address + count × 8` is below 2⁶⁴.
`shm::handler_manager` checks the byte count against the handler length.
Object views use `shm::segment::mapped` and the region payload check.
`sys::shm::map` checks the base for null before constructing the mapping.
`sys::shm::span` checks size and offset before pointer arithmetic and
requires an aligned, non-null result.
The value proofs cover rounding, per-CPU stride and
width, checked array/queue extents and the doubled ring extent under the
stated page and alignment bounds. Ring results cover power-of-two capacity,
8-byte records, rejection at 2³⁰ bytes, span, end, query and two-lap scan.
`shm::ring::Ring::end` returns `-EINVAL` exactly when the reservation
overflows or the tail exceeds the head.
Use positive capacity, slack within capacity, a reservation length below
2⁶⁴ and representable scan arithmetic. Available bytes are bounded for
ordered, capacity-consistent snapshots. Flag zero otherwise uses
wrapping subtraction.

**C ABI.** The visibility flag covers 524 local definitions, including
Rust APIs and seven mangled C-ABI callbacks outside `ffi.rs`. The
extraction checks each explicitly named symbol for a C ABI and origin
in `runtime/src/ffi.rs`. Visible functions there require an explicit
symbol except for Rust-ABI trait methods. The derived `COps::clone`
body remains in the graph. The proofs bind all 21 exports to their
individual block events and check the sole direct arithmetic assertion,
the Boolean uprobe offset. Dispatch multiplies the input length by zero
or one without overflow and selects a dangling pointer for an empty slice.
The proofs also cover ticket packing and unpacking, program and output
checks, map fallback, registration and rejected dispatch.

Initialization and detachment call `shm::session` functions. Ring polling
calls `shm::ring::poll_ringbuf`. Link validation runs in
`shm::handler_manager::create_link`. After a failed
perf check, block 4 sets `bad` and block 8 reads it. Excluding the
inconsistent path 4 → 8 → 11 proves that every path to link creation
checks the program. Rejection certificates identify the assignment and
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
constant in-range counts. For `is_some_and`, the zero-sized acquisition
function item uses a Boolean receiver. Its extracted `FnOnce` body calls
the same acquisition function for either value. Atomic loads supply
observations. The graph checks the skip counter effect omitted from the
value proofs. Raw walks allow every branch including unwind. Operand
equalities bind guards to the source. Interpreting branch outcomes,
standard library operations, drop glue and indirect calls relies on
their stated semantics. The proofs do not execute MIR, establish pointer
provenance or prove crash recovery of the whole shared segment.

The bounded process-private futex helpers `sys::lock::{wait_while, init_once}`
use relative timeouts and finite slice caps, and remain outside the SHM `retry`
value proofs. No unwind recovery is assumed for them.
An unwind from setup bypasses clearing `busy` in `init_once`. Unwinding
through `try_with` or `run_link` would bypass the busy reset or TLS
restoration. With `panic = "abort"`, a Rust panic terminates the process
without running unwind cleanup.
