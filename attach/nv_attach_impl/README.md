
# CUDA eBPF Attachment Implementation (bpftime-nv-attach)

This module provides CUDA attachment support for bpftime, allowing eBPF programs to be injected into and executed within CUDA kernels. It enables dynamic instrumentation, tracing, and modification of GPU code execution without requiring application recompilation or restarts.

## How It Works

The CUDA attachment implementation works through several mechanisms:

1. **CUDA API Interception**:
   - Uses Frida-gum to hook key CUDA runtime functions including `__cudaRegisterFatBinary`, `__cudaRegisterFunction`, `__cudaRegisterFatBinaryEnd`, and `cudaLaunchKernel`
   - Intercepts the binary data before it's passed to the CUDA driver

2. **PTX Code Transformation**:
   - Extracts PTX code from CUDA fat binaries
   - Patches the PTX by inserting instrumentation code at specific locations
   - Converts eBPF programs to PTX using LLVM-based transformations
   - Recompiles the modified PTX back to a binary format using NVCC

3. **Register Protection**:
   - Implements sophisticated register saving/restoration mechanisms
   - Ensures that the original kernel behavior is preserved
   - Handles various PTX register types and patterns

4. **Memory and Data Sharing**:
   - Sets up shared memory between host and device
   - Creates communication channels for passing data between eBPF and CUDA
   - Handles map information for eBPF maps

5. **Attachment Types**:
   - **Memory Capture**: Intercepts memory operations (load/store)
   - **Function Probes**: Executes at the beginning of CUDA kernel functions
   - **Return Probes**: Executes before kernel functions return

## Building

### Prerequisites

- CUDA Toolkit (tested with 12.6, other versions may also work)
- Frida-gum library
- LLVM for eBPF compilation
- C++20 compatible compiler
- Rust, Cargo and GNU Make

### Build steps

From the repository root, initialize the dependencies and build the CUDA
libraries and PTX passes in `target/release`.

```bash
git submodule update --init --recursive vm/llvm-jit third_party/ubpf third_party/bpftool
make cuda BPFTIME_CUDA_ROOT=/usr/local/cuda-12.6
```

The CUDA Makefile defaults to `BPFTIME_CUDA_ROOT=/usr/local/cuda` and
`LLVM_CONFIG=llvm-config`. Set either on the Make command line to select
a different installation. The root build fetches the Frida devkits if needed.
Use `BPFTIME_ENABLE_GDRCOPY=1` to enable optional GDRCopy support.
Run `make -C attach/nv_attach_impl test` for host and PTX tests, and
`make -C attach/nv_attach_impl native-test` on a machine with a CUDA device.

The host object imports the runtime ABI. Each preload library owns one
descriptor table shared by the CPU runtime and its GPU hooks. The Rust pass
crate uses `pass/compiler.cpp` for LLVM code generation.

## Implementation Details

### PTX Transformation

The module transforms eBPF instructions into PTX code by:

1. Generating an initial PTX representation using LLVM
2. Adding register guards to preserve register state
3. Filtering unnecessary headers and sections
4. Wrapping with trampoline code for proper execution

### Communication Channel

Each patched module receives the same pinned mailbox address in
`constData`. The device lock at byte 8 of `CommSharedMem` protects the
request through response consumption across modules on one GPU. The host
zeroes the mailbox once and uses the request and response flags for
handoff. Device-scope atomics do not serialize separate GPUs.
The `map_info` constant array supplies map metadata and direct buffers.

### Memory Capture

Memory operation interception works by:

1. Finding load/store operations in PTX using regex patterns
2. Injecting calls to custom functions before these operations
3. Passing memory addresses and data to the eBPF program

## Debugging

For debugging purposes, the code can:

- Dump PTX code to `/tmp` directories
- Print detailed logs about the patching process
- Show information about register usage and state

## Limitations

- Currently only supports specific CUDA version formats
- Requires a compatible NVCC version for recompilation
- May have performance overhead for complex kernels
- Limited to features supported by both eBPF and PTX

## Further Development

Future improvements planned for this module:

- Support for more CUDA versions and features
- Performance optimizations for reduced overhead
- Additional attachment points and capabilities
- Better integration with the bpftime ecosystem

## Configuration Reference

### Runtime Environment Variables

These variables are read at process startup (no rebuild required).

#### GPU Map & Thread Count

| Variable | Default | Description |
|----------|---------|-------------|
| `BPFTIME_MAP_GPU_THREAD_COUNT` | _(auto from map attributes)_ | Override the maximum GPU thread count for all GPU maps (e.g., `BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP`, ringbuf maps). Useful when the auto-computed value is too large and causes shared-memory allocation failures. Example: `BPFTIME_MAP_GPU_THREAD_COUNT=8192`. |

#### CUDA Compilation & Architecture

| Variable | Default | Description |
|----------|---------|-------------|
| `BPFTIME_SM_ARCH` | _(auto-detected via `cuCtxGetDevice`)_ | Override the CUDA SM (streaming-multiprocessor) architecture string used when recompiling patched PTX with `nvcc` (e.g., `sm_80`, `sm_90`). Useful when auto-detection fails or when cross-compiling for a different GPU. |
| `BPFTIME_CUDA_ROOT` | auto-detected | Set this environment variable to locate `cuobjdump` in a specific CUDA installation at runtime. |

#### PTX Pass Pipeline

| Variable | Default | Description |
|----------|---------|-------------|
| `BPFTIME_PTXPASS_LIBRARIES` | _(bundled default paths)_ | Colon-separated list of PTX-pass shared library (`.so`) paths. When set, overrides the default pass libraries. Example: `BPFTIME_PTXPASS_LIBRARIES=/path/to/libptxpass_kprobe_entry.so:/path/to/libptxpass_kretprobe.so`. |
| `BPFTIME_PTX_COMPILER_LIB` | _(bundled default path)_ | Path to the PTX compiler shared library (`libnv_attach_impl_ptx_compiler.so`). When set to a non-empty value, it fully overrides the default bundled path; unset or empty keeps the default. Use it together with `BPFTIME_PTXPASS_LIBRARIES` when the build-time absolute paths are not valid at runtime (for example, relocated or containerized deployments). |

#### GDRCopy Tuning (host-side GPU map reads)

| Variable | Default | Description |
|----------|---------|-------------|
| `BPFTIME_GPU_ARRAY_GDRCOPY` | `0` | Set to `1` to enable GDRCopy for host-side lookup of GPU array maps. Has no effect if `BPFTIME_ENABLE_GDRCOPY` was not set at build time, or if GDRCopy is unavailable at runtime (falls back to `cuMemcpyDtoH` silently). |
| `BPFTIME_GPU_ARRAY_GDRCOPY_MAX_PER_KEY_BYTES` | `4096` | Skip GDRCopy and fall back to `cuMemcpyDtoH` when the per-key copy size exceeds this threshold (bytes). Set to `0` to disable the threshold (always use GDRCopy when enabled). |

---

### Quick Reference

```bash
# Run with overrides at runtime
BPFTIME_MAP_GPU_THREAD_COUNT=8192 \
BPFTIME_SM_ARCH=sm_80 \
BPFTIME_GPU_ARRAY_GDRCOPY=1 \
BPFTIME_GPU_ARRAY_GDRCOPY_MAX_PER_KEY_BYTES=8192 \
LD_PRELOAD="$PWD/target/release/libbpftime-syscall-server.so" \
  ./my_cuda_probe
```
