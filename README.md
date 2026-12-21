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
`aarch64-unknown-linux-gnu`. See [test prerequisites](docs/results.md#tests).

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

**Detach disables callbacks and retains the mapping.** Use `ih_enable` to
reactivate the same bundle. Before `ih_reclaim_quiescent`, disable the site,
exclude new calls and drain all executions, including pending returns and
cached slot pointers. A zero counter cannot establish that exclusion.
Serialize cold operations and keep modules and callback data alive until
release. See the [bpftime integration guide](docs/bpftime-integration.md)
for register mapping, recovery, fork and signal requirements.

## Architecture and limits

- [Core](core/src) forbids unsafe Rust. It decodes supported x86 forms,
  relocates PC-relative instructions, validates emitted bytes, parses ELF64
  records, plans near mappings, lays out private trampoline pages and
  enforces reservation, generation and lifecycle rules.
- [ABI layer](ffi/src) handles raw Linux syscalls, memory protection, TLS,
  register saves and dispatch. Cold operations need readable procfs and
  room for 64 KiB mapping buffers. Load at startup to reserve initial-exec TLS.
- Capacity is 64 retained sites and 64 pending returns per thread. Additional
  return probes are skipped. Callback-induced reentry runs the original code.
  Nonlocal unwinding, x86 shadow-stack return probes, AMX and SVE/SME callback
  ABIs are outside the contract. There is no automatic reclamation or general
  multi-instruction live patcher.

## Evidence

| Check | Result |
| --- | --- |
| Lean 4 | 186 theorem declarations and a package-wide dependency audit |
| Dispatch text | 247 x86-64 bytes and 93 AArch64 words checked against assembled objects |
| Instruction tests | Native x86-64 and QEMU AArch64 compared with the Lean evaluators |
| Release linkage | Panic sentinel absent, seven exports on each target |
| Core tests | 12 native and 10 emulated tests passed, 3,757,646 installed instruction lengths matched |
| C integration | Shared and static on native x86_64 and AArch64 QEMU |
| Production size | 2,872 lines including assembly, build script and header |

The safe Rust core accounts for 1,508 lines (52.51%). The remaining
1,364 lines (47.49%) comprise 898 lines of ABI Rust, 388 of assembly, 22 of
build script and 56 of C declarations and comments. This split measures the
code boundary. Individual proofs establish specific properties within it.

[Verification scope](docs/verification.md) describes the extracted functions,
proved properties and dispatcher checks. Full instruction coverage, callback
behavior, concurrent execution and native Arm latency remain open.

### Pinned x86_64 latency

Earlier comparison with Gum, in median ns/call over five million-call samples per mode on CPU 0.
The [current paired measurements](docs/results.md#round-6-verification-and-performance) compare both revisions.
The GOT column uses a writable slot fixture.

| Mode | Inline | GOT callback | Frida Gum 17.27.6 |
| --- | ---: | ---: | ---: |
| Entry | 103.41 | 103.49 | 108.83 |
| Return | 212.10 | 211.88 | 177.24 |
| Integer override | 103.56 | 102.61 | 258.06 |

Direct pointer override measured 2.08 ns without callback dispatch. Run
`taskset -c 0 ./benchmarks/run.sh` on a host with CPU 0 available. See
[measurements and commands](docs/results.md) for baselines, 64-site attach
costs, RSS, stripped sizes and limitations.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT license](LICENSE)
