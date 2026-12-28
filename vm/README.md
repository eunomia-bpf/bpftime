# bpftime Virtual Machine (VM) Architecture

The [C API](vm-core/include/ebpf-vm.h) creates an opaque uBPF handle.
The host can interpret eBPF, use the uBPF JIT or load a native object
produced by the syscall server. See [example/main.c](example/main.c).

## Build

The core uses stable Rust with no workspace dependencies; AOT ELF loading lives in `runtime/`.
From the repository root, build the standalone uBPF configuration with

```sh
cargo build --locked --offline --release -p bpftime_vm --features std
```

For server-side AOT, build the full project with `make release FEATURES=llvm-aot`.
The [compiler README](https://github.com/eunomia-bpf/llvmbpf/blob/25e77ca8de0fc67d5b2098fde1fb737778e4ef4f/README.md) runs in the syscall server. The non-GPU
host VM has no LLVM dependency.

## Components

### 1. VM Core (`vm-core/`)

The core reserves one of 1,024 static handles per VM. `ebpf_create` returns
null when all are in use. Destroy each handle once to release its slot.
The uBPF adapter patches up to 256 instructions in 2 KiB of stack space.
Larger loads borrow one of four static buffers until the backend copies the
program. Loads fail without waiting if all four are busy or the program
exceeds uBPF's limit of 65,535 instructions.

Callers own each error returned by `ebpf_load` and must release it with
`free`, even after destroying the VM. The adapter uses uBPF's formatter for
requested diagnostics. It passes backend errors through or frees them when
discarded, including intermediate compilation failures.
The runtime requests no diagnostics. Native backends still allocate their
own storage and error strings.

- `src/lib.rs` owns the VM handle and the shared pool reservation logic.
- `src/ubpf.rs` implements the C entry points and binds the native uBPF API.
- `src/patch.rs` remaps helper calls and resolves LDDW pairs on a private copy
  of the program. Local calls keep their signed offsets.

### 2. Server-side AOT

On Linux x86-64, AArch64 and RISC-V 64, the syscall server calls
`llvmbpf_compiler::compile_aot_object` during `BPF_PROG_LOAD`. The Rust
compiler emits relocatable ELF in process through `libLLVM`. The handler
holds bytecode and the object in non-executable shared memory. Other
architectures, programs with local calls and loads without a compatible
shared library fall back to bytecode for uBPF.
`BPFTIME_DISABLE_JIT` selects interpreted execution.

On Linux x86-64, AArch64 and RISC-V 64, `bpftime_rs_prog_aot` checks ELF64 headers,
section and symbol ranges, the `bpf_main` entry and helper relocations on a
private snapshot. The loader sizes branch stubs from the relocation table,
then resolves each symbol once per relocation. It binds process-local
addresses before changing the code mapping from writable to executable.
The entry lasts until the next AOT load, unload or VM destruction.
A malformed object fails to load. ELF validation cannot establish the
safety of arbitrary native instructions.
Use trusted programs and restrict write access to the session.

## Development Guide

### Testing

From the repository root, run the patching tests and the standalone VM suite.

```sh
cargo test --locked --offline -p bpftime_vm --features native-tests --lib -- --test-threads=1
```

### Debugging

Enable debug output:
```bash
# Set environment variables
export BPFTIME_LOG_LEVEL=DEBUG

# Run with debug symbols
cargo build --locked --offline -p bpftime_vm --features std
```
