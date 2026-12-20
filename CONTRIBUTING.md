# Contributing

Start with a small reproducer and state which architecture, ABI and attachment
mode it exercises. Keep changes to relocation and validation in the safe core.
Reserve raw pointers, mapped memory, syscalls and register handling for the ABI
layer. Both crates ship without external runtime dependencies.

## Local checks

Run these commands from the repository root.

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p inline-hook-core -- --nocapture
./tests/run.sh
./tests/artifacts.sh
```

For the cross build, install the GNU AArch64 cross compiler, its libc headers,
QEMU user mode and the Rust target. Run the [cross tests](docs/results.md)
and include the architecture in your results. The two integration runs share
fixture paths, so run them sequentially in one checkout.

For a new instruction form, include signed-range edges, malformed or truncated
inputs, a changed output that validation rejects, and a native or emulated
execution test where possible. Document updates to [proof coverage](docs/verification.md)
and the [integration contract](docs/bpftime-integration.md). Count production
Rust, assembly and public headers including comments and blank lines against
the 3,000-line budget. Exclude only the proof harness file from the core count.

For performance changes, give the CPU, affinity, sample counts and both
baselines. Separate logical disable from quiescent release. Keep machine-specific
paths, raw captures and any private process data out of patches.

Report sensitive defects using the [security policy](SECURITY.md).
Contributions are licensed under the repository's MIT license.
