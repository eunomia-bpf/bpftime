# Rebuilding the Linux release

Use one checkout, the committed Cargo.lock and the same compiler, linker,
target sysroot and path for both runs. This test isolates the build directories.
Changing machines, checkout paths, libc or tool versions is a separate experiment.

## Provisioning

Install Rust 1.98.1 (48a229ceaefd4985c50990b14116b6d856af0985, LLVM 22.1.8),
the two Linux GNU targets, GNU binutils, GCC and the cross libc development
files. The reference run used Debian GCC 14.2.0-19 for both targets. The
build script selects the Rust distribution's LLD. AArch64 uses +lse.
Populate the Cargo cache before disconnecting.

```sh
rustup toolchain install 1.98.1 --profile minimal --component clippy,rustfmt
export RUSTUP_TOOLCHAIN=1.98.1
rustup target add x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu
cargo fetch --locked
```

## Offline comparison

```sh
export RUSTUP_TOOLCHAIN=1.98.1 CARGO_NET_OFFLINE=true
./tests/repro.sh
./tests/repro.sh aarch64
```

Each invocation runs two clean cargo build --frozen --release -p inline-hook
commands in separate empty target directories. The cross run adds
--target aarch64-unknown-linux-gnu. The script compares SHA-256 manifests
and the actual bytes of both outputs with cmp. Reference results follow.

| Target | File | SHA-256 |
| --- | --- | --- |
| x86-64 | libinline_hook.so | 22ed81526ab500d7769bab5d346c9a8d256262006ca2a2e919f464c4e09af356 |
| x86-64 | libinline_hook.a | db4b0df1a2b0aa8d0fff92d6f312670e87d9881528b81074f3211c3a3df376a2 |
| AArch64 | libinline_hook.so | 79da703fe658bdef93658b0396c0262d3e3aab98704ac2b5cd6686cc301efc85 |
| AArch64 | libinline_hook.a | 11c86a41c2e8099dc3c2838e31d77b0035865d1759460faca89ad61c65b57b71 |

## Verification inputs

The release build requires neither Lean nor upstream ISA downloads. For
proof replay, prefetch the archives and package caches using the
[workflow](../.github/workflows/ci.yml) before going offline.

| Input | Pin | SHA-256 or dependency record |
| --- | --- | --- |
| Lean Linux x86-64 | 4.36.0 | 2b7ab1ed8b92d2e6abfaf41344823b510064dbc9c0260cac73eb496ab2dea6eb |
| cargo-hax Linux x86-64 | 0.5.1 | 5ac30d212d682b9e4f83ae7de3611b03a9e1eb716a7c308909c166418e3941a9 |
| Aeneas | build-cfd79c8 | [backend pin](../verification/lakefile.toml) |
| hax-lean | v0.3.46 | [library pin](../verification/lakefile.toml) |
| jyh/x86lean | a27d5c2c185610c1b7aba965b9c9bb9c23b08512 | [source SHA-256 table](../tests/checks/public_isa.py) |
| leanprover/LNSym | 9dbef107d4ffc5d1e9b0816c5b3f70d97c4de57e | [source SHA-256 table](../tests/checks/public_isa.py) |

The network check runs python3 tests/checks/public_isa.py. It compares each marked
excerpt against hash-verified upstream files after removing comments and
tactic registrations. The checked-in excerpts compile offline. Keep the
generated Lake manifest, package directories, mathlib objects and extraction
tools at the same paths. For proof commands see [verification](verification.md).

## Tests

Run ./tests/run.sh followed by ./tests/check_abi.sh, then repeat both
commands with aarch64. QEMU user mode needs the cross sysroot.
Run ./fuzz/run.sh for deterministic parser and relocation coverage.
For coverage-guided testing with a local Clang installation including
compiler-rt, run the following commands. The driver consumes raw byte
slices and exports LLVMFuzzerTestOneInput.

```sh
CLANG=clang-19 ./fuzz/run.sh libfuzzer
target/fuzz/fuzz -runs=5000
```
