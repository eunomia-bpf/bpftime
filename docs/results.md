# Test and benchmark results, 2026-12-21

Linux 7.3.0-070300rc3-generic on an Intel Core Ultra 9 285K, Rust 1.98.1,
GCC 14.2 and QEMU user mode 10.0.13. The release profile uses size
optimization, one codegen unit, LTO and symbol stripping. See the
[earlier measurements](results-2026-12-19.md) and
[proof scope](verification.md).

## macOS on Apple Silicon

[GitHub Actions on macOS 26.7.3](https://github.com/eunomia-bpf/verihook/actions/runs/50787870241/job/156730394882)
ran the arm64 tests natively and the x86-64 binaries under Rosetta on
Apple Silicon. Both link modes passed full, fast and integer callbacks,
leave changes, overrides, thread-local returns, detach, enable, reclamation,
slot hooks, pointer exchange and negative cases. Each dylib exported eight
C functions and linked only to `/usr/lib/libSystem.B.dylib`.

On arm64, quiescent text updates passed. The runner denied live text
writes (`-13`), leaving the original bytes and behavior intact. Live slot
hooks succeeded. The translated Intel binary also passed live text patch
and restore. This run provides no physical Intel Mac measurement.

The `macos-latest` job at `3f5f9ee` used build 25G342 and Rust 1.98.1.
All 15 native core tests passed. Both targets built a dylib and static
archive. Anonymous private trampolines transitioned from RW to RX without
MAP_JIT. The native run exercised instruction-cache invalidation during
quiescent publication and restoration. It does not establish concurrent
inline publication on Apple Silicon.

## Armv9 Cortex-X925 (20-core AArch64, Linux 6.17, hardware PAC/BTI)

At `041d2f5` the physical Cortex-X925 reported `paca pacg bti atomics`.
The Linux 6.17 build used `+lse`. Native `isa_diff` matched Lean 4
`isa-check` byte for byte on **147/147 AArch64 programs and 10,113/10,113
concrete steps** without QEMU.

All five native suites passed. `leave` and `fast` checked callback paths.
`integration` ran 160,000 live CMODX cycles across 16 physical threads.
`got` measured 29.32 ns per entry on a full RELRO PIE. `late` exercised
`dlopen()` with `GLIBC_TUNABLES` unset.

The compact dispatch smoke run pinned 64 sites to CPU 0 and used five
samples of one million calls. The baseline ranged from 2.14 to 2.18 ns.

| Inline entry | ns/call |
| --- | ---: |
| Full | 56.26 |
| `IH_FAST_ABI` | 25.37 |
| `IH_INT_ONLY` | 25.32 |

RSS grew by 576 to 580 KiB. Direct `ih_pointer_replace` took 1.80 ns/call.

### Earlier Cortex-X925 measurements

Physical hardware at `d045c0a` reported `paca pacg bti`. All five native
test suites passed.

- `leave` covered inline and GOT live `ih_set_leave`, downgrade with a pending
  return, SP and `longjmp`. The `fast` suite also passed.
- `integration` ran 160,000 live detach/enable cycles across 16 physical
  threads and eight rounds, plus eight-thread churn, fork, FP forwarding,
  the 64-frame bound, signal reentry, a parked return, relocation and byte
  restoration.
- `got` exercised a full RELRO PIE, eight callers, 20,000 cycles and DSO
  module filtering. Entry took 33.74 ns in that test.
- `late` loaded the library with `dlopen` and `GLIBC_TUNABLES` unset.

CPU 0 latency medians in ns per call used three runs of five samples of
1,000,000 calls each, with 64 sites. The baseline was 2.15 ns.

| Path | Full | IH_FAST_ABI | IH_INT_ONLY | RSS change |
| --- | ---: | ---: | ---: | ---: |
| Inline entry | 68.89 | 39.92 | 39.71 | +576 KiB |
| Inline return | 147.04 | 84.54 | 83.44 | +576 KiB |
| Inline override | 68.75 | 39.26 | 39.58 | — |
| GOT entry | 68.18 | 39.14 | 38.84 | +640 KiB |
| GOT return | 147.03 | 81.74 | 83.81 | — |
| GOT override | 68.90 | 39.13 | 38.98 | — |

Direct pointer replacement with `ih_pointer_replace` took 2.15 ns with
+60 KiB RSS. A dash means no separate RSS figure was recorded.

## Round 9 late loading and live return probes

The release libraries use 593 bytes of initial-exec TLS on x86-64 and 592
on AArch64, both aligned to eight. Native Linux and AArch64 QEMU loaded
the DSO with `GLIBC_TUNABLES` unset. Both also passed the shared and static
tests for inline and GOT entry-only `longjmp`, live upgrade, downgrade,
exact entry SP on return and stale handles. Each combination ran 65
cross-thread downgrades with a pending return on the same calling thread,
then delivered another return callback and reclaimed the site.

CPU 0 medians in ns per call from `./benchmarks/run.sh` use the same
64-site setup and five million-call samples as Round 8. Drop is the full
median minus the corresponding fast median.

| Path | Full | IH_FAST_ABI | Drop | IH_INT_ONLY | Drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inline entry | 115.13 | 31.05 | 84.08 | 31.35 | 83.78 |
| Inline return | 234.71 | 69.94 | 164.77 | 69.62 | 165.09 |
| Inline override | 114.99 | 30.63 | 84.36 | 31.11 | 83.88 |
| GOT entry | 115.65 | 30.24 | 85.41 | 31.33 | 84.32 |
| GOT return | 234.98 | 68.34 | 166.64 | 69.01 | 165.97 |
| GOT override | 115.03 | 31.10 | 83.93 | 30.46 | 84.57 |

Full inline entry and return increased by 11.41 and 21.98 ns from Round 8.
Both fast modes skip the stack save area and header initialization.
The Gum medians were 108.97, 177.28 and 257.85 ns. Direct replacement
took 2.09 ns. Shared CPU scheduling affects these comparisons.
The Lean differential tests matched 29 native and 31 emulated steps.

## Round 8 calling conventions

`./benchmarks/run.sh` pins each measurement process to CPU 0. The callback
benchmarks use 64 installed sites, 10,000 warmup calls and five samples of
one million calls to a single target. Each cell reports median elapsed ns per
call, including the call itself. Drop is the difference from the full path
in ns. The GOT benchmark calls through a writable slot. The release shared
object was 28,648 bytes on x86-64 and 20,176 bytes on AArch64.

| Path | Full | IH_FAST_ABI | Drop | IH_INT_ONLY | Drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inline entry | 103.72 | 31.73 | 71.99 | 30.52 | 73.20 |
| Inline return | 212.73 | 67.53 | 145.20 | 67.93 | 144.80 |
| Inline override | 103.49 | 31.20 | 72.29 | 31.07 | 72.42 |
| GOT entry | 103.20 | 30.40 | 72.80 | 31.85 | 71.35 |
| GOT return | 212.35 | 68.62 | 143.73 | 67.37 | 144.98 |
| GOT override | 102.90 | 31.38 | 71.52 | 31.30 | 71.60 |

The corresponding Gum medians were 108.85, 177.31 and 258.72 ns for entry,
return and override. Direct pointer substitution took 2.09 ns. Unmodified
calls ranged from 1.99 to 2.06 ns. Small differences between the fast paths
can change direction on this shared CPU. That earlier run used QEMU for Arm.

Both library formats passed native and emulated tests for eight variadic
doubles, 128-bit integers, two- and four-double structures, indirect results,
nested override, live installation and GOT churn. Each architecture exercised
20,000 disable/enable cycles per GOT mode and library format. Intel hotpatch
also ran in all modes. The Rust planner tests cover four 16-byte probe shapes
and forward and backward trampoline addresses.

## Round 7 verification

Lean checked 186 explicit theorem declarations, including private helper
lemmas. The breakdown is 124 core, planning and shared results, 21 x86-64
and 41 AArch64. The [scope report](verification.md) distinguishes
instruction semantics, extracted code and frame transfer checks.
Both dispatcher objects matched the Lean tables. The linked instruction
tests matched at the observation points after 19 x86-64 and 28 AArch64 steps.

Compared with the release library saved before the ELF policy move at
`aba88ae`, the median hit times in ns were as follows. The same executable
loaded each library in alternating order, with five processes per build
and path on CPU 0. Each process reported a median of five million-call samples.

| Path | Entry | Return | Override |
| --- | ---: | ---: | ---: |
| Inline, before | 103.11 | 212.26 | 102.87 |
| Inline, after | 103.09 | 211.95 | 103.16 |
| GOT, before | 102.99 | 212.20 | 102.92 |
| GOT, after | 102.86 | 212.06 | 102.84 |

The largest increase was 0.29 ns for inline override. These measurements
on a shared machine cannot establish an absence of regressions.

## Round 6 verification and performance

The CMake project enables C only. The C11 header, tests, example and
benchmark drivers need no C++ compiler. The release shared objects list
only libc and the respective Linux loader as dynamic dependencies.
The static and shared builds passed the same callback tests on each target.

We compared the previous release build at `fe3b128` with this revision by
running the same executable against each shared library on CPU 0. Each
number is the median of five processes per revision in interleaved order.
Each process uses the 64-site benchmark and five million-call samples
described below. All timings are ns per operation. Each pair shows
previous / current.

| Path | Mode | Hit | Attach | Disable | Reclaim |
| --- | --- | ---: | ---: | ---: | ---: |
| Inline | Entry | 110.57 / 103.24 | 20613.89 / 20242.41 | 59.11 / 62.39 | 4077.42 / 4151.73 |
| GOT | Entry | 103.55 / 102.82 | 38099.23 / 36826.73 | 46.53 / 57.38 | 13481.25 / 13737.27 |
| Inline | Return | 213.34 / 212.33 | 19946.88 / 19394.33 | 63.06 / 77.75 | 4012.95 / 4057.12 |
| GOT | Return | 213.86 / 212.18 | 37385.81 / 37464.25 | 56.52 / 53.27 | 13130.84 / 12970.67 |
| Inline | Override | 103.82 / 102.92 | 19716.38 / 19616.41 | 52.53 / 60.53 | 3940.95 / 3749.28 |
| GOT | Override | 103.04 / 102.91 | 37312.75 / 36575.03 | 55.52 / 56.28 | 13293.84 / 13298.34 |

The x86 dispatcher disassembly matched across builds. No hit median rose
in this comparison. Disable and reclaim costs varied in both directions.
Other batches on this shared host showed substantial scheduling noise.
These measurements cannot rule out all regressions or predict native Arm
latency.

## Earlier x86_64 comparison with Gum

The following latency and RSS figures predate the decoder refactor.

Run `taskset -c 0 ./benchmarks/run.sh`. The script checks the SHA256 of
the Frida Gum 17.27.6 Linux x86_64 devkit. Each row is a fresh process
with 64 generated functions. Latency measures one indirect call target
after 10,000 warmup checks, taking the median of five samples of one
million calls each. The baseline uses the unmodified function. Entry reads
argument zero, return observes the result and override adds 42 to the input.
Gum uses a probe listener, a call listener and ordinary replacement.

All time columns are ns. Attach, disable or restore, and reclaim or flush
are one batch divided by 64. Disable leaves the inline and GOT callback
sites mapped. Gum detaches or reverts and then flushes. Direct replacement
restores the original pointer during reversal and has no reclaim operation.

| Path | Mode | Baseline | Hit | Attach | Disable or restore | Reclaim or flush |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Inline | Entry | 2.06 | 103.41 | 20047.67 | 45.42 | 4103.05 |
| GOT | Entry | 2.04 | 103.49 | 37278.75 | 41.66 | 13475.11 |
| Gum | Entry | 2.06 | 108.83 | 70685.17 | 3547.48 | 1.48 |
| Inline | Return | 2.05 | 212.10 | 20881.78 | 52.39 | 4085.34 |
| GOT | Return | 2.02 | 211.88 | 37654.84 | 57.11 | 13867.59 |
| Gum | Return | 2.04 | 177.24 | 71508.12 | 3831.42 | 1.75 |
| Inline | Override | 2.04 | 103.56 | 20109.42 | 55.14 | 4728.56 |
| GOT | Override | 2.05 | 102.61 | 38317.05 | 53.97 | 13328.22 |
| Gum | Override | 2.05 | 258.06 | 72918.80 | 3374.92 | 1.45 |
| Direct slot | Override | 2.03 | 2.08 | 10708.34 | 10289.84 | — |

The direct row calls a supplied native replacement with no listener. Its
empty final timing interval measured 0.50 ns per site. The slot benchmarks
use writable function-pointer slots and cache the selected pointer for
the timed loop. They exclude lookup, PLT traversal and RELRO changes.
Integration tests separately exercise real eagerly bound slots.

RSS in bytes comes from /proc/self/statm after initialization and listener
creation, immediately after attaching 64 sites and after the hit loop.
Warmed and attached values were identical for every row.

| Path | Mode | Before | Attached | Growth |
| --- | --- | ---: | ---: | ---: |
| Inline | Entry | 1687552 | 2342912 | 655360 |
| GOT | Entry | 1622016 | 2273280 | 651264 |
| Gum | Entry | 6369280 | 8884224 | 2514944 |
| Inline | Return | 1847296 | 2498560 | 651264 |
| GOT | Return | 1695744 | 2347008 | 651264 |
| Gum | Return | 6414336 | 8892416 | 2478080 |
| Inline | Override | 1687552 | 2342912 | 655360 |
| GOT | Override | 1699840 | 2351104 | 651264 |
| Gum | Override | 6324224 | 8699904 | 2375680 |
| Direct slot | Override | 1822720 | 1884160 | 61440 |

Gum returned faster in this run. Inline entry and override had lower
median latency, with lower measured attachment cost and RSS growth.
One pinned batch on a shared machine cannot establish statistical
significance. Other verification work was running on the host. RSS includes
first-touch effects. No upstream workload was measured.

## Tests

```sh
./tests/check_format.sh
cargo fmt --all -- --check
rustfmt --edition 2021 --check fuzz/input.rs
python3 tests/checks/check_lines.py
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p verihook-core -- --nocapture
./tests/run.sh
./tests/artifacts.sh
rustup target add aarch64-unknown-linux-gnu
sudo apt-get install gcc-aarch64-linux-gnu qemu-user
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER='qemu-aarch64 -R 8G -L /usr/aarch64-linux-gnu' \
  cargo test -p verihook-core --target aarch64-unknown-linux-gnu -- --nocapture
./tests/run.sh aarch64
./tests/artifacts.sh aarch64
```

Formatting and Clippy passed. All 19 native and 16 cross-target core tests
passed. The Linux differential tests compared 3,731,090 instructions in eleven
installed x86_64 ELF64 shared objects against iced-x86, with 69,099 explicit rejections,
and matched 161,080 supported encodings from 500,000 generated inputs.
Of 15,550 exported FUNC/IFUNC symbols including aliases, 15,023 had
supported prologues and 14,925 allowed a validated eight-byte relocation.
None of the exports qualified for the opt-in hotpatch layout. The dedicated
fixture did. The property tests rejected 97,536 corruptions or truncations,
checked one million stack operations with 499,210 overflow rejections
and visited 12,012 retention schedules.

On Ubuntu 24.04 under QEMU 8.2.2, the first live attach returned `-12`
(`ENOMEM`) while allocating nearby code. Reserving 8 GiB of guest virtual
address space with `-R 8G` lets QEMU manage the guest layout separately
from host mappings. The native libc test also exercises an ENDBR64 entry
followed by an EVEX register broadcast on that runner.

Both link modes passed live attachment, restoration, errno, signal reentry,
callback recursion, fork, closed stdin, 64-frame overflow, parked returns,
FP forwarding and PIE/DSO GOT checks. The live stress loop ran eight rounds
with 16 callers and 20,000 disable/enable cycles per round.

| Target | Link | Calls during live test | Entry hits |
| --- | --- | ---: | ---: |
| x86_64 | Shared | 575045 | 255249 |
| x86_64 | Static | 741342 | 332292 |
| AArch64 QEMU | Shared | 2595075 | 532666 |
| AArch64 QEMU | Static | 2617295 | 533971 |

The counts depend on scheduling. Emulation demonstrates functional behavior
without establishing native arm64 performance or hardware race freedom.

## Footprint

| Product | Bytes |
| --- | ---: |
| Stripped x86_64 shared library | 25928 |
| Stripped AArch64 shared library | 21136 |
| x86_64 static archive | 4492320 |
| AArch64 static archive | 4707554 |
| Stripped measurement DSO retaining Gum and benchmark code | 10570016 |
| Gum devkit static archive | 87567514 |
| Initial-exec TLS per thread, x86_64 / AArch64 | 593 / 592 |

Archives include unused members. Each retained callback site uses a code
page and a metadata page. The table below records the physical
lines at the time of the measurement, including comments and blank lines.
For current counts and the SLOC limit see the
[production budget](verification.md#production-source-budget).

| File | Lines |
| --- | ---: |
| core/src/aarch64.rs | 89 |
| core/src/elf.rs | 205 |
| core/src/got.rs | 47 |
| core/src/hotpatch.rs | 14 |
| core/src/layout.rs | 82 |
| core/src/lib.rs | 52 |
| core/src/lifecycle.rs | 42 |
| core/src/maps.rs | 83 |
| core/src/patch.rs | 208 |
| core/src/registry.rs | 103 |
| core/src/return_stack.rs | 21 |
| core/src/thunk.rs | 142 |
| core/src/validator.rs | 106 |
| core/src/x86.rs | 428 |
| ffi/build.rs | 23 |
| ffi/src/aarch64.S | 164 |
| ffi/src/darwin.h | 14 |
| ffi/src/darwin.rs | 96 |
| ffi/src/got.rs | 74 |
| ffi/src/lib.rs | 570 |
| ffi/src/linux.rs | 118 |
| ffi/src/x86_64.S | 212 |
| include/inline_hook.h | 65 |
| total | 2958 |
