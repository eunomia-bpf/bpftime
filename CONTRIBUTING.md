# Contributing

Start with a small reproducer and state which architecture, ABI and attachment
mode it exercises. Keep changes to relocation and validation in the safe core.
Reserve raw pointers, mapped memory, syscalls and register handling for the ABI
layer. All crates ship without external runtime dependencies.

## Pull requests

Use the [pull request template](.github/pull_request_template.md). Start with
the exact request and a public link when available. Give a reproducer with
the observed result and explain why the proposed change is necessary. Report
costs separately for installation, callback dispatch and reclamation. Mark
missing measurements explicitly. Keep private details out of quotations.

## Local checks

On Linux, use Rust 1.98.1 and run from the repository root.

```sh
./tests/check_format.sh
cargo fmt --all -- --check
rustfmt --edition 2021 --check fuzz/input.rs
python3 tests/checks/check_lines.py
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace -- --nocapture
./tests/run.sh
./tests/artifacts.sh
./tests/check_abi.sh
./tests/repro.sh
```

For the cross build, install the GNU AArch64 cross compiler, its libc headers,
QEMU user mode and the Rust target. Run the [cross tests](docs/results.md)
and include the architecture in your results. The two integration runs share
fixture paths, so run them sequentially in one checkout.

On Apple Silicon run the following commands with the Xcode command line tools.
The Intel test binary runs under Rosetta on this host.

~~~sh
rustup component add llvm-tools-preview
cargo test --locked -p verihook
cargo build --locked --release -p inline-hook
./tests/macos.sh arm64 target/release
rustup target add x86_64-apple-darwin
cargo build --locked --release -p inline-hook --target x86_64-apple-darwin
./tests/macos.sh x86_64 target/x86_64-apple-darwin/release
~~~

## Review gates

For a new instruction form, include signed-range edges, malformed or truncated
inputs, a changed output that validation rejects, and a native or emulated
execution test where possible. Document updates to [proof coverage](docs/verification.md)
and the [integration contract](docs/bpftime-integration.md).
Use default rustfmt (100 columns) without configuration files or skip attributes.
The [production budget](docs/verification.md#production-source-budget) caps
total production at 4,700 SLOC including the header and caps
the platform boundary at 2,250 SLOC, including assembly and the build script. The
safe core must contribute at least 51% of total production SLOC. Report
physical lines as well.

After a Rust change, regenerate with `./verification/extract.sh` and commit
the output. Repeat extraction and check for a clean diff. Run `lake build`
and `lake build isa-check` in `verification/` with the pinned dependencies.
Check direct theorem coverage and the package axiom audit. Run
`python3 tests/checks/isa_diff.py` from the root and verify both Linux dispatchers
with `python3 tests/checks/check_asm_proof_sync.py` followed by the architecture.
Report native and translated runs separately. Check all workflow jobs
before merging.

For performance changes, give the CPU, affinity, sample counts and both
baselines. Separate logical disable from quiescent release. Keep machine-specific
paths, raw captures and any private process data out of patches.

Report sensitive defects using the [security policy](SECURITY.md).
Contributions are licensed under the repository's MIT license.
