# bpftime-inline-hook

Observe Linux function calls from C with entry callbacks, return
callbacks and integer or pointer overrides. Use an inline hook for a function
entry, or wrap a single eagerly bound GOT slot to leave target code untouched.
The library supports x86_64 SysV and AArch64 AAPCS64. It implements the
[scoped bpftime backend](https://github.com/eunomia-bpf/bpftime/issues/1419)
and builds as both a shared library and a static archive.

The hit path uses no heap allocation, locks, worker threads, syscalls or
logging. Callbacks must follow the same contract and preserve host errno.
Both Rust crates use `no_std` and have no external runtime Cargo dependencies.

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

### Embedding

With this checkout under `third_party/bpftime-inline-hook`, link the static
target or select `inline_hook::shared` for dynamic linkage.

```cmake
add_subdirectory(third_party/bpftime-inline-hook)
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
  enforces reservation, generation and lifecycle rules.
- [ABI layer](ffi/src) handles raw Linux syscalls, memory protection, TLS,
  register saves and dispatch. Cold operations need readable procfs and
  room for 64 KiB mapping buffers. Initial-exec TLS uses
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
| Lean 4 | 92/92 extracted functions named directly in theorem statements, package-wide dependency audit |
| Dispatch text | 588 x86-64 bytes and 180 AArch64 words checked against assembled objects |
| Instruction tests | 16,075 steps across native x86-64 and QEMU AArch64, plus 6,400 upstream branch vectors |
| Concurrent access | Lean proofs for arbitrary event sets under explicit ordering and fetch assumptions |
| Regression checks | 32,775 deterministic fuzz inputs, concrete Rust UB checks with Miri, ABI and [offline rebuilds](docs/reproducibility.md) |
| Release linkage | Panic sentinel absent, eight exports on each target |
| Core tests | 16 native and 14 emulated tests passed, 3,757,639 installed instruction lengths matched |
| C integration | Shared and static on native x86_64 and AArch64 QEMU |
| Production size | 2,778 lines including assembly, build script and header |

The safe Rust core contains 1,613 lines (58.06%). The other 1,165 lines
include 748 lines of ABI Rust, 340 of assembly, 13 of build script and 64 of
C declarations and comments. The [proof scope](docs/verification.md) explains
the distinction between function references, instruction semantics, register
transfer checks and end-to-end guarantees.

## Armv9 Cortex-X925 (20-core AArch64, Linux 6.17, hardware PAC/BTI)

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
