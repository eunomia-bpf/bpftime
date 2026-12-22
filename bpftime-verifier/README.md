# bpftime-verifier

The optional verifier checks raw eBPF instructions against the helpers and maps
available to the calling thread. Initialize the engine and its submodules once.

```sh
git submodule update --init --recursive bpftime-verifier/ebpf-verifier
cargo test --manifest-path bpftime-verifier/Cargo.toml --offline
```

The standalone crate needs a C++20 compiler, CMake and Boost headers. It has no
registry dependencies. The former C++ headers have been replaced by a Rust API.

```rust
use bpftime_verifier::{set_helpers, set_maps, verify};

set_helpers([(1, None)]); // Linux map lookup
set_maps(vec![[2333, 1, 8, 4, 8192].into()]); // fd, type, key size, value size, entries
verify(&[0x2000000b7, 0x95], c"uprobe/read").unwrap();
```

Use `Some(Prototype { ... })` for a custom helper. Each setter replaces the
current thread's registrations. Verification returns `Err(String)` on rejection.

The repository build enables the preload and JSON entry points with
`-DENABLE_EBPF_VERIFIER=ON`. With unit testing enabled, build the
`bpftime_verifier_tests` target and run `ctest --test-dir build -R verifier`
to include the runtime-backed JSON import and rollback cases.
