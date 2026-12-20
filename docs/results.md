# Test and benchmark results, 2026-12-20

Linux 7.3.0-070300rc3-generic on an Intel Core Ultra 9 285K, Rust 1.98.1,
GCC 14.2 and QEMU user mode 10.0.13. The release profile uses size
optimization, one codegen unit, LTO and symbol stripping. See the
[earlier measurements](results-2026-12-19.md) and
[proof scope and timings](verification.md).

## Native x86_64 comparison

The latency and RSS results below predate the decoder refactor. Only the
functional tests, verification and library sizes were refreshed afterward.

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
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p inline-hook-core -- --nocapture
./tests/run.sh
./tests/artifacts.sh
rustup target add aarch64-unknown-linux-gnu
sudo apt-get install gcc-aarch64-linux-gnu qemu-user
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER='qemu-aarch64 -R 8G -L /usr/aarch64-linux-gnu' \
  cargo test -p inline-hook-core --target aarch64-unknown-linux-gnu -- --nocapture
./tests/run.sh aarch64
./tests/artifacts.sh aarch64
```

Formatting and Clippy passed. All 12 native and 10 cross-target core tests
passed. The two extra native tests compared 3,606,121 instructions in ten
installed x86_64 ELF64 shared objects against iced-x86, with 42,648 explicit rejections,
and matched 168,263 supported encodings from 500,000 generated inputs.
Of 18,528 exported FUNC/IFUNC symbols including aliases, 18,088 had
supported prologues and 17,860 allowed a validated eight-byte relocation.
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
| x86_64 | Shared | 523744 | 190357 |
| x86_64 | Static | 513558 | 208536 |
| AArch64 QEMU | Shared | 4979341 | 851429 |
| AArch64 QEMU | Static | 3166519 | 443845 |

The counts depend on scheduling. Emulation demonstrates functional behavior
without establishing native arm64 performance or hardware race freedom.

## Footprint

| Product | Bytes |
| --- | ---: |
| Stripped x86_64 shared library | 27696 |
| Stripped AArch64 shared library | 18504 |
| x86_64 static archive | 4486020 |
| AArch64 static archive | 4700118 |
| Stripped measurement DSO retaining Gum and benchmark code | 10570016 |
| Gum devkit static archive | 87567514 |
| Initial-exec TLS per thread, x86_64 / AArch64 | 4288 / 1552 |

Archives include unused members. Each retained callback site uses a code
page and a metadata page. Production counts include comments and blank lines.

```sh
git ls-files 'core/src/*.rs' ':!core/src/proofs.rs' 'ffi/src/*' 'include/*' | xargs wc -l
```

| File | Lines |
| --- | ---: |
| core/src/aarch64.rs | 89 |
| core/src/elf.rs | 143 |
| core/src/hotpatch.rs | 14 |
| core/src/lib.rs | 48 |
| core/src/lifecycle.rs | 42 |
| core/src/return_stack.rs | 24 |
| core/src/thunk.rs | 78 |
| core/src/validator.rs | 95 |
| core/src/x86.rs | 424 |
| ffi/src/aarch64.S | 179 |
| ffi/src/got.rs | 247 |
| ffi/src/lib.rs | 896 |
| ffi/src/linux.rs | 194 |
| ffi/src/x86_64.S | 209 |
| include/inline_hook.h | 62 |
| total | 2744 |
