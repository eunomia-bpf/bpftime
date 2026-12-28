# Installation and Test

## Table of Contents

<!-- TOC -->

- [Building and Test](#building-and-test)
  - [Table of Contents](#table-of-contents)
  - [Use release archives](#use-release-archives)
  - [Use docker image](#use-docker-image)
  - [Install Dependencies](#install-dependencies)
    - [Server-side AOT](#server-side-aot)
    - [Compile with userspace verifier](#compile-with-userspace-verifier)
    - [Testing targets](#testing-targets)

<!-- /TOC -->

## Use release archives

Releases published from the `Build and push docker image` workflow carry three
assets next to the release notes:

- `bpftime-<version>-src.tar.gz`: the tagged source tree including every
  submodule. GitHub's automatic "Source code" archives omit submodules and do
  not build; use this archive for source builds and package recipes.
- `bpftime-<version>-linux-amd64-ubuntu24.04.tar.gz`: the `~/.bpftime`
  install directory from the release Docker image (`release`).
  It is built on Ubuntu 24.04 and links against its system libraries; on
  other distributions, build from the source archive instead.
- `SHA256SUMS`: checksums of both archives.

```bash
sha256sum -c --ignore-missing SHA256SUMS
mkdir -p ~/.bpftime
tar -xzf bpftime-<version>-linux-amd64-ubuntu24.04.tar.gz -C ~/.bpftime --strip-components=1
export PATH="$PATH:$HOME/.bpftime"
```

The `bpftime` CLI looks for its libraries in `~/.bpftime`; pass
`--install-location <dir>` if you unpack them elsewhere.

## Use docker image

We provide a docker image for building and testing bpftime.

```bash
# run the container
docker run -it --rm --name test_bpftime -v "$(pwd)":/workdir -w /workdir ghcr.io/eunomia-bpf/bpftime:latest /bin/bash
# start another shell in the container (If needed)
docker exec -it test_bpftime /bin/bash
```

Or build the docker from dockerfile:

```bash
git submodule update --init --recursive
docker build .
```

## Install Dependencies

On Linux, install stable Rust and the native dependencies. For Ubuntu use

```sh
sudo apt-get install build-essential git curl xz-utils pkg-config libelf-dev zlib1g-dev libssl-dev libboost-dev clang llvm llvm-dev
git submodule update --init --recursive
make deps
```

`make deps` caches the two prebuilt Frida devkits in `third_party/frida`.
Copy this directory and the initialized submodules when preparing an offline build.
The lockfiles use local packages only. Default builds omit `vm/llvm-jit`.
Linux x86-64 and AArch64 require `third_party/bpftime-inline-hook` by default
(see [Linux inline probes](attach/README.md#linux-inline-probes)).

### Build and install all things

```sh
cargo build --release --locked --offline
make install
export PATH="$HOME/.bpftime:$PATH"
bpftime --help
```

`make build` selects the debug profile. `make release` enables optimization and
LTO. `make install PREFIX=/path/to/directory` installs the two commands and
three preload libraries together. Use `bpftime -i /path/to/directory` for
that installation. The default is `~/.bpftime`.

Use `runtime/include` and `target/release/include` with
`target/release/libbpftime_runtime.a` for embedding. The
[direct example](example/runtime_library/) demonstrates linkage and cleanup.

### Build on macOS (Apple Silicon)

With the command line developer tools installed, build the portable components
and run the example with `cargo build --release --locked --offline -p bpftime_runtime --features std`
and `make -C example/runtime_library test`.

### Server-side AOT

Install LLVM 15 or later and run `make install FEATURES=llvm-aot`. Set
`LLVM_CONFIG` to the desired llvm-config executable if several are installed.
Install the backend module beside the syscall server. The non-GPU host
uses uBPF in both configurations and does not link LLVM. See the
[VM loading contract](vm/README.md#2-server-side-aot) for supported objects
and the trust boundary.

### Compile with userspace verifier

Run `make install FEATURES=verifier` or use `FEATURES=verifier,llvm-aot` for
both providers. The verifier requires a C++20 compiler, Boost headers and the
recursive verifier submodules.

### Testing targets

```sh
make test
cargo test --locked --offline -p bpftime-verifier
cargo test --locked --offline -p bpftime_vm
make -C example/runtime_library test
```
