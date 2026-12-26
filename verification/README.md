# Rust verification

One Lake package mirrors the 20 Cargo crates at `verification/<crate-dir>/`.
Internal Rust and C ABI functions use the same extraction and proof rules.
The goal is full coverage, tracked in [#1814](https://github.com/eunomia-bpf/bpftime/issues/1814).
This snapshot covers a subset of each crate.

## Reproduce on Linux x86-64

The [workflow](../.github/workflows/verification.yml) runs on pull requests
and pushes to `master` that change `verification/**`, `hax.toml` or the workflow
itself. For Rust-only changes, run it manually or use the commands below.
The pinned Rust nightly needs Miri for standard library MIR. With Lean on PATH,
run these commands from the repository root. The dependency installation is
only needed for the first build. CI also downloads the Mathlib cache.

```sh
./verification/extract.sh
python3 verification/check_proofs.py
(cd verification && python3 lean-deps.py && lake build Audit)
python3 verification/workspace.py
git diff --exit-code -- verification hax.toml
test -z "$(git ls-files --others --exclude-standard verification)"
```

## Coverage

**264 of 4,616 local bodies (5.72%) have an extracted definition with a
checked property, including 73 of 234 C ABI bodies (31.20%).** This includes
72 of 770 global initializers. Excluding initializers gives 192 of 3,846
bodies. Some properties cover a single branch or forwarding contract.

Local and C ABI columns show covered/total. The other columns count
**uncovered** bodies. Unsafe means an unsafe function signature, Raw means
a direct raw pointer argument or return type, and Assembly means an inline
assembly statement in the body. These flags overlap. Other counts bodies
with none of them. The flags describe the source. They do not identify
every unsafe block, nested pointer, integer-encoded address or indirect call.

| Crate | Local | C ABI | Unsafe | Raw | Assembly | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| agent | 8/139 | 1/12 | 10 | 15 | 2 | 116 |
| attach/bpf_iter_attach_impl | 2/85 | 0/0 | 6 | 1 | 0 | 76 |
| attach/common | 8/172 | 0/0 | 15 | 6 | 1 | 147 |
| attach/common/host | 5/65 | 0/0 | 2 | 0 | 0 | 58 |
| attach/frida_uprobe_attach_impl | 4/57 | 0/9 | 14 | 12 | 0 | 35 |
| attach/kernel_user_map_impl | 6/121 | 0/1 | 4 | 13 | 0 | 100 |
| attach/nv_attach_impl | 1/576 | 1/22 | 71 | 36 | 1 | 496 |
| attach/perf_event_attach_impl | 2/183 | 0/0 | 12 | 2 | 1 | 167 |
| attach/syscall_trace_attach_impl | 2/127 | 0/4 | 7 | 6 | 0 | 115 |
| attach/text_segment_transformer | 4/56 | 2/8 | 6 | 9 | 1 | 41 |
| attach/trap_uprobe_attach_impl | 4/107 | 0/9 | 14 | 7 | 2 | 86 |
| bpftime-verifier | 15/55 | 4/5 | 2 | 10 | 0 | 30 |
| runtime | 181/1544 | 58/104 | 174 | 147 | 3 | 1113 |
| syscall-server | 6/661 | 2/37 | 72 | 74 | 0 | 550 |
| syscall-server/standalone | 3/122 | 1/6 | 5 | 3 | 0 | 113 |
| tools/bpftimetool | 1/130 | 0/3 | 6 | 4 | 0 | 122 |
| tools/build | 1/30 | 0/0 | 1 | 0 | 0 | 28 |
| tools/cli | 2/285 | 1/5 | 14 | 3 | 0 | 267 |
| tools/object | 2/7 | 2/3 | 1 | 1 | 0 | 4 |
| vm/vm-core | 7/94 | 1/6 | 10 | 6 | 0 | 77 |
| **Total** | 264/4616 | 73/234 | 446 | 355 | 11 | 3741 |

The denominator comes from default-feature Linux x86-64 MIR for 21 Cargo
library and binary targets, including compiler-generated bodies. Tests,
build scripts and other configurations are outside it. For the numerator,
`workspace.py` joins the selected structured bodies to emitted source
locations, then to target bodies by file, span, item path and ABI after
`lake build Audit`. Loop helpers and trait dictionaries add no extra credit.
The `bpftimetool` scenario selects the library with `libbpf` and the CLI
feature off to avoid a same-name binary. Its one matched function is
feature-independent. Both default targets are in the denominator.

Each run of `workspace.py` writes `verification/boundaries.tsv` locally.
This untracked inventory lists each C ABI body and every body
with any of the three flags, including covered ones. A 1 marks a present
flag. The source column gives the Cargo target's file and line and column
range. Shared source can appear in two targets. The script uses the actual
ABI and interned types in Charon, so macro exports and functions with no
raw pointer arguments are included.

## What the proofs establish

* **Runtime storage** covers alignment, exact cursor advance for arbitrarily
  many successful ring reservations, query selection, stripe tagging, bucket
  bounds, slot offsets, segment size arithmetic, contention errors, cancelled
  releases and PID handling on a nonmatching slot. The cursor theorem
  links successive heads and permits arbitrary observed tails and slack
  within capacity. Separate results cover overflow, reversed cursors and
  insufficient space.
* **Maps and admission** cover conflicting access flags for LRU per-CPU maps,
  shared per-CPU stride alignment, bloom sizing steps, segment bit bounds,
  perf record headers, stack mixing at seed zero, indirect call rejection
  in signal mode, wide instruction payload skipping and the JIT check for
  backward jumps. Configuration proofs show which defaults survive overrides.
  BTF checks cover the task iterator ID and two thread offsets.
* **ABI** includes long map name rejection, missing execution inputs, map
  operation codes, argument order and both lookup outcomes for the handler,
  name and data accessors. Global removal is proved only as delegation to
  the session removal entry. The verifier covers conversion of all
  five input fields, helper registration and lookup, both missing and present
  prototypes, output writes and exact supported map types.
* **Other crates** include VM instruction fields, ELF program header offsets, AOT
  chunk write-back, null VM destruction, x86-64 register mapping and a
  decoder branch, VMA permissions, epoll classification, process residency,
  object open/close and callback hook load/store selection. Some targets
  currently have only a small arithmetic, constant or forwarding result.

## Proof boundary

[Selections](../hax.toml) generate `Extraction/Funs.lean` for each crate.
It imports `Extraction/Types.lean` only when the crate has extracted types.
Proofs import `Extraction.Funs` directly. For
`attach/common` and `syscall-server`, the Lake source root is one level
deeper under `lean/` to keep the parent output separate from its nested
Cargo package. Each library imports its extraction and `Verification` modules.

[Emission](emit.py) resolves scenario paths from Cargo and Lake. It includes
the selected standard library MIR implementations, disambiguates Boolean
joins and mutable return signatures, links shared definitions and turns
missing interfaces into parameters. [Primitives](Primitives.lean) supplies
types for unavailable operations. Native byte conversions use little-endian
implementations on this target. Erased size observations are independent
parameters. Theorems use the emitted Rust definitions directly.

`Platform`, `Handles` and `Calls` have no supplied instances or assumed laws.
For example, an execution proof assumes that a pointer conversion returns
no value and proves which error the boundary returns. It says nothing about
when the pointer conversion succeeds. Repeated applications to identical
inputs are pure Lean terms. The results do not establish state transitions,
atomic ordering, memory safety, foreign code behavior or whole-program
correctness. Stateful reasoning will require explicit memory, ownership,
callback and scheduling semantics.

[Audit](Audit.lean) checks transitive dependencies of every imported project
declaration, including constants and generated code. Only `propext`,
`Classical.choice` and `Quot.sound` are allowed. Every extracted function or
constant in `Extraction.Funs` needs a direct reference in a theorem statement.
This checks linkage. The theorem itself determines the strength of the result.

## Remaining work

The 161 outstanding C ABI bodies comprise 72 with both an unsafe signature
and a raw pointer, 40 with only an unsafe signature, seven with only a raw
pointer, two with all three flags, one with only inline assembly and 39 with
none. See `verification/boundaries.tsv` for the per-function inventory.

**Runtime FFI** has 40 of 43 bodies covered in `runtime/src/ffi.rs`. These
three need further translation work.

| Entry points | Missing support |
| --- | --- |
| `bpftime_rs_shm_remove` | Function-item dispatch for the unlink operation passed to the session file helper |
| `bpftime_poll_from_ringbuf` | Optional C callback type and callback effects |
| `bpftime_attach_ctx_register_ops` | The callback-bearing operations table must preserve access to its signal field |

**Other observed translation gaps** include nested-loop returns in PID
insertion and stripe acquisition, symbolic execution of the bounded lock
loop, pointer exposure and branch joins in the queue, mutable iterator
lifetimes in configuration copy, slice metadata in decimal parsing and
executable mappings, and pattern translation in log level parsing.
The text transformer decoder, header parsing, further hash probing and
allocator traversal still need work. The verifier's program entry takes
three C callbacks. Its raw verification, map cloning and snapshot paths
remain outside the proof. The table includes unselected bodies too.
No exhaustive translation failure is claimed for those bodies.
