# Installation and Test

## Table of Contents

<!-- TOC -->

- [Building and Test](#building-and-test)
  - [Table of Contents](#table-of-contents)
  - [Use release archives](#use-release-archives)
  - [Use docker image](#use-docker-image)
  - [Install Dependencies](#install-dependencies)
    - [Build and install all things](#build-and-install-all-things)
    - [Build on macOS (Apple Silicon)](#build-on-macos-apple-silicon)
  - [Detailed things about building](#detailed-things-about-building)
    - [build options](#build-options)
    - [Build and install the complete runtime in release mode(With ubpf jit)](#build-and-install-the-complete-runtime-in-release-modewith-ubpf-jit)
    - [Build and install the complete runtime in debug mode(With ubpf jit)](#build-and-install-the-complete-runtime-in-debug-modewith-ubpf-jit)
    - [Build and install the complete runtime in release mode(With llvm jit)](#build-and-install-the-complete-runtime-in-release-modewith-llvm-jit)
    - [Compile with LTO enabled](#compile-with-lto-enabled)
    - [Compile with userspace verifier](#compile-with-userspace-verifier)
    - [Compile with libbpf disabled](#compile-with-libbpf-disabled)
    - [Reduce the size of the agent](#reduce-the-size-of-the-agent)
    - [Testing targets](#testing-targets)
  - [Compile only the vm (No runtime, No uprobe)](#compile-only-the-vm-no-runtime-no-uprobe)
  - [More compile options](#more-compile-options)

<!-- /TOC -->

## Use release archives

Releases published from the `Build and push docker image` workflow carry three
assets next to the release notes:

- `bpftime-<version>-src.tar.gz`: the tagged source tree including every
  submodule. GitHub's automatic "Source code" archives omit submodules and do
  not build; use this archive for source builds and package recipes.
- `bpftime-<version>-linux-amd64-ubuntu24.04.tar.gz`: the `~/.bpftime`
  install directory from the release Docker image (`RelWithDebInfo`, LLVM JIT).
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

Install the required packages:

```bash
sudo apt-get update && sudo apt-get install \
        libelf1 libelf-dev libssl-dev zlib1g-dev make cmake git libboost-all-dev \
        binutils-dev libyaml-cpp-dev ca-certificates clang llvm pkg-config llvm-dev
git submodule update --init --recursive
```

We've tested on Ubuntu 23.04. The recommended `gcc` >= 12.0.0 `clang` >= 16.0.0. It's recommanded to use `libboost1.74-all-dev`.

On Ubuntu 20.04, you may need to manually switch to gcc-12.

### Build and install all things

Install all things that could be installed to `~/.bpftime`, includes:

- `bpftime`: A cli tool used for injecting agent & server to userspace programs
- `bpftime-vm`: A cli tool used for compiling eBPF programs into native programs, or run the compiled program
- `bpftimetool`: A cli tool used to manage things stored in shared memory, such as the data of maps or programs
- `bpftime_daemon`: An executable used for implementing the similar thing like syscall server, but don't need to be injected to the userspace program
- `libbpftime-agent.so`, `libbpftime-agent-transformer.so`: Libraries needed by bpftime agent
- `libbpftime-syscall-server.so`: Library needed by bpftime syscall server

Build with makefile:

```bash
make release JOBS=$(nproc) # Build and install the runtime
export PATH=$PATH:~/.bpftime
```

Or you can also build with `cmake`(The Makefile is a wrapper of cmake commands):

```bash
cmake -Bbuild  -DCMAKE_BUILD_TYPE:STRING=Release \
           -DSPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_INFO
cmake --build build --config Release --target install
export PATH=$PATH:~/.bpftime
```

Then you can run cli:

```console
$ bpftime
Usage: bpftime [OPTIONS] <COMMAND>
...
```

See the [Makefile](https://github.com/eunomia-bpf/bpftime/blob/master/Makefile) for some common commands.

### Build on macOS (Apple Silicon)

The cross-platform core of bpftime builds on macOS `arm64` (Apple Silicon), using the same configuration as the `Build on macOS` GitHub Actions workflow. Components that depend on the Linux kernel UAPI, `seccomp` or `LD_PRELOAD` — libbpf support, `bpftime-syscall-server` and `bpftime_daemon` — are not available on macOS.

Install the build tools and initialize the submodules:

```bash
brew install cmake ninja boost
git submodule update --init --recursive
```

Configure and build the runtime with the uBPF interpreter and its ARM64 JIT:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBPFTIME_BUILD_WITH_LIBBPF=OFF \
  -DBPFTIME_LLVM_JIT=OFF \
  -DBPFTIME_UBPF_JIT=ON \
  -DBUILD_BPFTIME_DAEMON=OFF \
  -DBPFTIME_ENABLE_FRIDA=OFF \
  -DBPFTIME_ENABLE_CUDA_ATTACH=OFF \
  -DENABLE_EBPF_VERIFIER=OFF
cmake --build build --target runtime
```

`BPFTIME_ENABLE_FRIDA` defaults to `ON` on non-RISC-V platforms; the configuration above sets it `OFF` to match the CI gate and avoid any Frida devkit download. To build the Frida-based userspace uprobe backend, pass `-DBPFTIME_ENABLE_FRIDA=ON` instead: CMake then downloads the pinned Frida Core and Frida Gum `macos-arm64` devkits into `third_party/frida/` and builds the `bpftime_frida_uprobe_attach_impl` target together with the runtime.

On macOS `arm64` the supported scope is the `runtime` library (shared-memory maps, helpers and handler management), the `ubpf` VM (interpreter and JIT) and the optional `bpftime_frida_uprobe_attach_impl` Frida backend. Everything requiring the Linux kernel UAPI, `seccomp` or `LD_PRELOAD` — libbpf, the syscall server and the daemon — remains Linux-only.

## Detailed things about building

We use cmake as build system.

### build options

You may be interested in the following cmake options:

- `CMAKE_BUILD_TYPE`: Specify the build type. It could be `Debug`, `Release`, `MinSizeRel` or `RelWithDebInfo`. If you are not going to debug bpftime, you just need to set it to `Release`. Default to `Debug`.
- `BPFTIME_ENABLE_UNIT_TESTING`: Whether to build unit test targets. See `Testing targets` for details. Default to `NO`.
- `BPFTIME_ENABLE_LTO`: Whether to enable Link Time Optimization. Enabling this may increase the compile time, but it may lead to a better performance. Default to `No`.
- Ccache is used automatically when it is found on the system; there is no build option to toggle it.
- `BPFTIME_ENABLE_ASAN`: Enable Address Sanitizer to detect memory errors. Default to `OFF`.
- `ENABLE_EBPF_VERIFIER`: Whether to enable userspace eBPF verifier. Default to `OFF`.
- `BPFTIME_LLVM_JIT`: Whether to use LLVM JIT as the ebpf runtime. Requires LLVM >= 15. It's recommended to enable this, since the ubpf intepreter is no longer maintained. Default to `ON`.
- `BPFTIME_UBPF_JIT`: Whether to use uBPF JIT backend. Default to `ON`.
- `LLVM_DIR`: Specify the installing directory of LLVM. CMake may not discover the LLVM installation by default. Set this option to the directory that contains `LLVMConfig.cmake`, such as `/usr/lib/llvm-15/cmake` on Ubuntu
- `BUILD_BPFTIME_DAEMON`: Build with the daemon for loading the eBPF program into the kernel and using the kernel verifier. Default to `ON`.
- `BPFTIME_BUILD_WITH_LIBBPF`: Build bpftime with libbpf. When disabled, it can only be run in userspace but can be easily ported to other platforms, e.g. macOS. Default to `ON`.
- `BPFTIME_BUILD_STATIC_LIB`: Build bpftime runtime into a whole static libraries. It can be easily linked into other programs. Default to `OFF`.
- `BPFTIME_ENABLE_MPK`: Enable Memory Protection Keys for the shared memory. Default to `OFF`.
- `BPFTIME_ENABLE_IOURING_EXT`: Enable iouring helpers extensions. Default to `OFF`.
- `ENABLE_PROBE_WRITE_CHECK`: Enable the probe write check. It will check the bpf_probe_write_user operation and report the error if the probe write address is invalid. Default to `ON`.
- `ENABLE_PROBE_READ_CHECK`: Enable the probe read check. It will check the bpf_probe_write operation and report the error if the probe read address is invalid. Default to `ON`.
- `BPFTIME_ENABLE_CUDA_ATTACH`: Enable CUDA/GPU attach support. Requires `BPFTIME_CUDA_ROOT` to be set to the CUDA installation directory (e.g., `/usr/local/cuda-12.8`). Default to `OFF`.
- `BPFTIME_CUDA_ROOT`: Specify the root directory of CUDA installation. Required when `BPFTIME_ENABLE_CUDA_ATTACH=1`.
- `BPFTIME_WARNINGS_AS_ERRORS`: Treat compiler warnings as errors. Default to `OFF`.

Please see <https://github.com/eunomia-bpf/bpftime/blob/master/cmake/StandardSettings.cmake> forall the build options.

### Build and install the complete runtime in release mode(With ubpf jit)

```bash
cmake -Bbuild -DCMAKE_BUILD_TYPE=Release -DBPFTIME_ENABLE_LTO=NO
cmake --build build --config Release --target install
```

### Build and install the complete runtime in debug mode(With ubpf jit)

```bash
cmake -Bbuild -DCMAKE_BUILD_TYPE=Debug -DBPFTIME_ENABLE_LTO=NO
cmake --build build --config Debug --target install
```

### Build and install the complete runtime in release mode(With llvm jit)

```bash
cmake -Bbuild -DCMAKE_BUILD_TYPE=Release -DBPFTIME_ENABLE_LTO=NO -DBPFTIME_LLVM_JIT=YES
cmake --build build --config RelWithDebInfo --target install
```

### Compile with LTO enabled

Just set `BPFTIME_ENABLE_LTO` to `YES`

For example, build  the package, with llvm-jit and LTO enabled:

```sh
cmake -Bbuild -DCMAKE_BUILD_TYPE=Release -DBPFTIME_ENABLE_LTO=YES -DBPFTIME_LLVM_JIT=YES
cmake --build build --config RelWithDebInfo --target install
```

### Compile with userspace verifier

Note that we are using <https://github.com/vbpf/ebpf-verifier> as userspace verifier. It's not perfect, and may not support some features (such as ringbuf)

```sh
cmake -DBPFTIME_LLVM_JIT=NO -DENABLE_EBPF_VERIFIER=YES -DCMAKE_BUILD_TYPE=Release -B build
cmake --build build --config Release --target install
```

### Compile with libbpf disabled

This flag can be used to compile `bpftime` on macOS. It will disable all the libbpf related libraries and features that are used in bpftime.

```sh
cmake -Bbuild -DCMAKE_BUILD_TYPE:STRING=RelWithDebInfo -DBPFTIME_BUILD_WITH_LIBBPF=OFF
cmake --build build --config RelWithDebInfo  --target install -j$(JOBS)
```

### Reduce the size of the agent

Most of `libbpftime-agent.so` is the statically linked LLVM that `BPFTIME_LLVM_JIT=ON` (the default) brings in. Frida and the other dependencies add only a few MB. If you do not need the LLVM JIT or `bpftime-aot`, build without it; programs then run on the uBPF VM, which becomes the default VM:

```sh
cmake -Bbuild -DCMAKE_BUILD_TYPE=Release -DBPFTIME_LLVM_JIT=OFF
cmake --build build --config Release --target install
```

Sizes of `libbpftime-agent.so` from the same `Release` build tree (x86-64, GCC 12, LLVM 15):

| | `BPFTIME_LLVM_JIT=ON` | `BPFTIME_LLVM_JIT=OFF` |
| --- | --- | --- |
| file | 76.4 MB | 28.4 MB |
| after `strip --strip-debug` | 61.5 MB | 13.5 MB |
| `.text` | 30.9 MB | 3.1 MB |
| resident agent pages in a process started with `LD_PRELOAD` | 27 MB | 4.6 MB |

A smaller agent is read and mapped faster, which mainly shortens the first injection into a process (`bpftime attach` or `LD_PRELOAD`) when the file is not in the page cache. Running `strip --strip-debug` on the installed `libbpftime-agent.so` removes the debug sections as well, at the cost of symbolized backtraces.

### Compile with CUDA/GPU attach support

To enable CUDA attach support, set `BPFTIME_ENABLE_CUDA_ATTACH=1` and specify the CUDA installation path:

```sh
# Example with CUDA 12.8
cmake -Bbuild -DCMAKE_BUILD_TYPE=Release -DBPFTIME_ENABLE_CUDA_ATTACH=1 -DBPFTIME_CUDA_ROOT=/usr/local/cuda-12.8
cmake --build build --config Release --target install
```

Note: Ensure that `BPFTIME_CUDA_ROOT` points to your CUDA installation directory (e.g., `/usr/local/cuda-12.8`, `/usr/local/cuda-12.6`, etc.).

### Testing targets

We have some targets for unit testing, they are:

- `bpftime_daemon_tests`
- `bpftime_runtime_tests`
- `llvm_jit_tests`

These targets will only be enabled when `BPFTIME_ENABLE_UNIT_TESTING` was set to `YES`.

Build and run them to test, for example:

```sh
cmake -DCMAKE_PREFIX_PATH=/usr/include/llvm -DBPFTIME_LLVM_JIT=YES -DBPFTIME_ENABLE_UNIT_TESTING=YES -DCMAKE_BUILD_TYPE=Release -B build
cmake --build build --config RelWithDebInfo --target bpftime_runtime_tests
sudo ./build/runtime/unit-test/bpftime_runtime_tests
```

## Compile only the vm (No runtime, No uprobe)

For a lightweight build without the runtime (only vm library and LLVM JIT):

```bash
make build-vm # build the simple vm with a simple jit
make build-llvm # build the vm with llvm jit
```

## More compile options

See <https://github.com/eunomia-bpf/bpftime/blob/master/cmake/StandardSettings.cmake> for all cmake build options.

