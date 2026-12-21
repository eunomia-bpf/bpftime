# verihook

*Formerly `bpftime-inline-hook`.*

Observe Linux and macOS function calls from C or Rust with entry callbacks, return
callbacks and integer or pointer overrides. Use an inline hook for a function
entry, or wrap a single eagerly bound GOT slot to leave target code untouched.
The library supports x86-64 and AArch64. It implements the
[scoped bpftime backend](https://github.com/eunomia-bpf/bpftime/issues/1419)
and builds as both a shared library and a static archive.

The Linux hit path uses no heap allocation, locks, worker threads, syscalls or
logging. Callbacks must follow the same contract and preserve host errno.
Rust callers can depend on [`verihook`](ffi/rust) directly and supply their
own panic handler. See the [embedding example](docs/bpftime-integration.md).
All crates use `no_std` and have no external runtime dependencies.

## Quickstart

Use Linux with glibc, a GNU C compiler and Rust 1.98.1. Run from the checkout.

```sh
cargo build --release -p inline-hook
cc -std=c11 -O2 -fPIE -pie -fno-builtin-abs -Wl,-z,now,-z,relro \
  -Iinclude examples/hooks.c -Ltarget/release -linline_hook \
  -Wl,-rpath,"$PWD/target/release" -o target/inline_demo
target/inline_demo
```

[The example](examples/hooks.c) counts one inline call and one call through
the PIE's `abs` slot. Success is silent with exit code zero. For static
linkage replace the library and search flags with
`target/release/libinline_hook.a`. Use the [public header](include/inline_hook.h)
with C11. The build and tests require no C++ compiler, headers or runtime.

### macOS

Use Rust 1.98.1 and the Xcode command line tools. On Apple Silicon run

~~~sh
rustup component add llvm-tools-preview
cargo build --locked --release -p inline-hook
./tests/macos.sh arm64 target/release
~~~

Link `target/release/libinline_hook.dylib` or `libinline_hook.a` with
`include/inline_hook.h`. For Intel builds see [Contributing](CONTRIBUTING.md).
Use `ih_attach` on code in your own process or supply an already resolved,
unsigned slot to `ih_got_attach` or `ih_pointer_replace`. Mach-O symbol
discovery is unsupported. `ih_got_find` clears a valid output and returns
`-95`. The port targets arm64 and x86-64, excluding arm64e signed slots.

Trampolines use anonymous private pages written before switching to RX.
Quiescent text changes use a writable private copy, invalidate the
instruction cache and restore RX. Keep the whole page idle during attach
and reclamation. Live inline changes require executable write access and
can fail with `-13` under platform policy. Hardened processes that prohibit
these transitions are outside the tested configuration. Mach-O thread-local
storage may allocate on first access. Avoid callbacks during loader or
thread initialization.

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

### Linux embedding

With this checkout under `third_party/verihook`, link the static
target or select `inline_hook::shared` for dynamic linkage.

```cmake
add_subdirectory(third_party/verihook)
target_link_libraries(my_app PRIVATE inline_hook::static)
```

To build the example and install the libraries, header and pkg-config entry
under a local prefix, run the following.

```sh
cmake -S . -B target/cmake -DINLINE_HOOK_EXAMPLE=ON \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build target/cmake
target/cmake/inline_demo
cmake --install target/cmake
PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig" pkg-config --cflags --libs inline_hook
```

For an AArch64 cross build, set the CMake C compiler to
`aarch64-linux-gnu-gcc` and `INLINE_HOOK_RUST_TARGET` to
`aarch64-unknown-linux-gnu`. AArch64 builds require FEAT_LSE (Armv8.1-A atomics). See [test prerequisites](docs/results.md#tests).

## Choosing a hook

| API | Use when | Important constraint |
| --- | --- | --- |
| `ih_attach` with `IH_QUIESCENT` | You can exclude execution of the affected pages | Target pages briefly lose execute permission |
| `ih_attach` with `IH_LIVE` | Other threads may be calling the target | Restricted atomic window and temporary RWX target pages |
| `ih_got_find` and `ih_got_attach` | Only one module's calls should be observed | Stable loader list, eager binding and `IH_LIVE` |
| `ih_pointer_replace` | You have an ABI-compatible direct replacement | No generic callbacks, caller owns restoration |

On x86, live attachment requires one aligned eight-byte instruction after
ENDBR, or explicitly owned pre-entry padding with `IH_HOTPATCH`. Arm64 live
attachment accepts NOP or a direct B after supported landing pads. Generated
code changes from RW to RX. Unsupported windows and out-of-range relocations
return negative errors. Keep any non-null handle returned with an error.

Use `ih_set_leave(site, callback)` to add or change a return probe on an
inline or GOT site. Pass `NULL` to stop reserving return frames. Entry-only
calls keep the original return address, including when the target exits
through `longjmp`. Each pending return samples the callback again and pops
its frame even if that callback is now null. Drain pending calls before
allowing nonlocal exits or freeing old callbacks.

**Detach disables callbacks and retains the mapping.** Use `ih_enable` to
reactivate the same bundle. Before `ih_reclaim_quiescent`, disable the site,
exclude new calls and drain all executions, including pending returns and
cached slot pointers. A zero counter cannot establish that exclusion.
Serialize cold operations and keep modules and callback data alive until
release. See the [bpftime integration guide](docs/bpftime-integration.md)
for register mapping, recovery, fork and signal requirements.

## Calling conventions

The default preserves the full register snapshot. For standard function entries,
combine one of the following with the installation flags for inline or GOT hooks.

* `IH_FAST_ABI` preserves the integer argument and result registers, XMM0–7
  on entry and XMM0–1 on return on x86, or Q0–7 on entry and Q0–3 on return
  on Arm. The callback may use SIMD. The stubs also forward AL, R10 and the
  Arm indirect result pointer X8. Use full mode for x87 results, wide vector
  arguments or results, nonstandard conventions and arbitrary instruction sites.
* `IH_INT_ONLY` omits vector saves. Every callback and everything it calls must
  leave FP and SIMD untouched. Inspect optimized code even for integer source.

Both fast modes provide integer entry arguments, IP, entry SP and the primary
result register. On leave, arguments are zero. The `flags` and `gpr` fields
are zero throughout. Override supplies a single integer or pointer result and
skips the original and leave. Combining both fast flags returns `-22`.
On Arm, fast leave uses `br x16` to the caller. Use full mode when a guarded
caller requires a return instruction at that boundary.

## Architecture and limits

- [Core](core/src) forbids unsafe Rust. It decodes supported x86 forms,
  relocates PC-relative instructions, validates emitted bytes, parses ELF64
  records, plans near mappings, lays out private trampoline pages and
  enforces reservation, generation and lifecycle rules. x86 indirect calls
  (`FF /2` and `FF /3`, including `FF D0`) return `-95` before publication.
  Copying them would put the trampoline return address on the stack.
- [ABI layer](ffi/src) handles raw Linux syscalls, memory protection, TLS,
  register saves and dispatch. Linux cold operations need readable procfs and
  room for 64 KiB mapping buffers. Linux initial-exec TLS uses
  593 bytes on x86-64 and 592 on AArch64. Late `dlopen` needs that much
  remaining static TLS plus any loader padding. Full x86 dispatch reserves
  2,688 bytes on the stack aligned to 64 bytes.
- Capacity is 64 retained sites and 64 pending returns per thread. Additional
  return probes are skipped. Callback-induced reentry runs the original code.
  Nonlocal exits through callbacks or pending return stubs, x86 shadow-stack
  return probes, AMX and SVE/SME callback ABIs are outside the contract. There is no automatic reclamation or general
  multi-instruction live patcher.

## Evidence

| Check | Result |
| --- | --- |
| Lean 4 | 93/93 extracted functions named directly in theorem statements, package-wide dependency audit |
| Dispatch text | 588 x86-64 bytes and 180 AArch64 words checked against assembled objects |
| Instruction tests | 16,075 steps across native x86-64 and QEMU AArch64, plus 6,400 upstream branch vectors |
| Concurrent access | Lean proofs for arbitrary event sets under explicit ordering and fetch assumptions |
| Regression checks | 32,775 deterministic fuzz inputs, concrete Rust UB checks with Miri, ABI and [offline rebuilds](docs/reproducibility.md) |
| Release linkage | Panic sentinel absent, eight exports on each target |
| Core tests | 17 native and 15 emulated Linux tests passed, 3,751,100 installed instruction lengths matched |
| C integration | Shared and static on native x86_64 and AArch64 QEMU |
| Production size | 3,354 physical lines, 2,997 nonblank, noncomment lines (SLOC) |

The safe Rust core accounts for 1,816 physical lines (54.14%) and 1,619 SLOC
(54.02%). The [production budget](docs/verification.md#production-source-budget)
includes the ABI layer, assembly, build script and public header.
The [proof scope](docs/verification.md) explains
the distinction between function references, instruction semantics, register
transfer checks and end-to-end guarantees.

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

### Round 9 pinned x86_64 latency

Median ns per call on CPU 0. Each drop is the full median minus the fast
median. Each process measured five samples of one million calls.

| Path | Full | IH_FAST_ABI | Drop | IH_INT_ONLY | Drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inline entry | 115.13 | 31.05 | 84.08 | 31.35 | 83.78 |
| Inline return | 234.71 | 69.94 | 164.77 | 69.62 | 165.09 |
| Inline override | 114.99 | 30.63 | 84.36 | 31.11 | 83.88 |
| GOT entry | 115.65 | 30.24 | 85.41 | 31.33 | 84.32 |
| GOT return | 234.98 | 68.34 | 166.64 | 69.01 | 165.97 |
| GOT override | 115.03 | 31.10 | 83.93 | 30.46 | 84.57 |

Run `./benchmarks/run.sh` on an x86-64 host with CPU 0 available. See the
[results](docs/results.md) for setup, limitations and earlier comparisons.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT license](LICENSE)
