# bpftime Virtual Machine (VM) Architecture

The bpftime VM subsystem provides a high-performance, modular framework for executing eBPF programs in userspace. It features multiple execution backends, advanced optimization capabilities, and seamless integration with the bpftime runtime system.

## Architecture Overview

Callers use the [C API](vm-core/include/ebpf-vm.h) to create an opaque VM
and select a backend by name. The Rust core dispatches directly to uBPF or
through the optional LLVM adapter. See [example/main.c](example/main.c).

## Build

The core requires a current stable Rust compiler and has no crate dependencies.
From the repository root, build the standalone uBPF configuration with

```sh
cmake -S vm -B build-vm -DCMAKE_BUILD_TYPE=Release \
  -DBPFTIME_UBPF_JIT=ON -DBPFTIME_LLVM_JIT=OFF -DBPFTIME_ENABLE_UNIT_TESTING=ON
cmake --build build-vm
```

Enable `BPFTIME_LLVM_JIT` to include the [LLVM backend](llvm-jit/README.md).

## Components

### 1. VM Core (`vm-core/`)

The core reserves one of 1,024 static handles per VM. `ebpf_create` returns
null when all are in use. Destroy each handle once to release its slot.
The uBPF adapter patches up to 256 instructions in 2 KiB of stack space.
Larger loads borrow one of four static buffers until the backend copies the
program. Loads fail without waiting if all four are busy or the program
exceeds uBPF's limit of 65,535 instructions.

Callers own each error returned by `ebpf_load` or `ebpf_compile` and must
release it with `free`, even after destroying the VM. The core uses `strdup`
only for requested adapter diagnostics. It passes backend errors through
or frees them when discarded, including intermediate compilation failures.
The runtime requests no diagnostics. Native backends still allocate their
own storage and error strings.

- `src/lib.rs` exposes the C entry points and selects the backend.
- `src/ubpf.rs` binds the native uBPF API.
- `src/patch.rs` remaps helper calls and resolves LDDW pairs on a private copy
  of the program. Local calls keep their signed offsets.

**Core Functions:**
```c
// VM lifecycle management
struct ebpf_vm *ebpf_create(const char *vm_name);
void ebpf_destroy(struct ebpf_vm *vm);

// Code loading and execution
int ebpf_load(struct ebpf_vm *vm, const void *code, uint32_t code_len, char **errmsg);
int ebpf_exec(const struct ebpf_vm *vm, void *mem, size_t mem_len, uint64_t *result);

// Compilation
ebpf_jit_fn ebpf_compile(struct ebpf_vm *vm, char **errmsg);
```

### 2. Compatibility Layer (`compat/`)

The uBPF target supplies the upstream library. The LLVM adapter returns a
static table of C function pointers from `register_llvm_vm_factory`. Its layout
matches the Rust `#[repr(C)]` table. C++ types stay behind this boundary.

### 3. LLVM JIT Backend (`llvm-jit/`)

High-performance JIT/AOT compiler using LLVM infrastructure. This is the primary backend for production use.

**Architecture:**
```
eBPF Bytecode → LLVM IR → Optimization Passes → Native Code/PTX
```

**Key Components:**
- `llvm_bpf_jit.hpp` - Main JIT compiler class
- `compiler.cpp` - eBPF to LLVM IR compiler
- `optimizer.cpp` - LLVM optimization passes
- `native_code_gen.cpp` - Native code generation
- `ptx_code_gen.cpp` - CUDA PTX generation

**Features:**
- Just-In-Time (JIT) compilation
- Ahead-Of-Time (AOT) compilation  
- CUDA/GPU support via PTX
- Aggressive optimizations
- Helper function inlining

### 4. uBPF Backend (`vm-core/src/ubpf.rs`)

Lightweight interpreter and basic JIT backend based on the uBPF project.

**Features:**
- Simple interpreter mode
- Basic JIT compilation
- Lower memory footprint
- Compatibility fallback

**Limitations:**
- Helper IDs map to slots 1 through 63. Slot zero is reserved.
- Less optimization compared to LLVM backend
- No GPU support

## VM Backends

The build selects the available backends. Each handle owns its backend state.
An unknown or disabled backend name returns `NULL`. Direct references retain
the enabled backends at link time without startup constructors.

### Backend Comparison

| Feature | LLVM JIT | uBPF |
|---------|----------|------|
| JIT Compilation | ✓ (Advanced) | ✓ (Basic) |
| AOT Compilation | ✓ | ✗ |
| Interpreter | ✗ | ✓ |
| GPU Support | ✓ | ✗ |
| Helper Inlining | ✓ | ✗ |
| Performance | Excellent | Good |
| Memory Usage | Higher | Lower |
| Compile Time | Slower | Faster |

### Selecting a Backend

```c
// Create VM with specific backend
struct ebpf_vm *vm = ebpf_create("llvm");  // High performance
struct ebpf_vm *vm = ebpf_create("ubpf");  // Lightweight
```

## API Reference

See [ebpf-vm.h](vm-core/include/ebpf-vm.h) for the public C API,
including helper registration, LDDW callbacks and AOT loading.

## Advanced Features

### GPU Execution Support

The LLVM backend supports generating PTX code for NVIDIA GPUs.

### Ahead-Of-Time (AOT) Compilation

The [AOT command](../tools/aot/src/lib.rs) compiles through the LLVM instance.
Load an object with `ebpf_load_aot_object` on an LLVM handle.

### Inline Map Operations

The LLVM backend can inline map operations using registered array map descriptors.

## Performance Optimizations

### LLVM Optimization Pipeline

The LLVM backend applies sophisticated optimizations:

1. **IR Generation**: Convert eBPF to LLVM IR
2. **Standard Passes**: Apply LLVM's optimization pipeline
3. **eBPF-Specific Passes**:
   - Helper function inlining
   - Map operation optimization
   - Bounds check elimination
4. **Code Generation**: Generate optimized native code

### Memory Management

- **Stack Size**: 512 bytes (configurable via `EBPF_STACK_SIZE`)
- **Max Instructions**: 65536 (configurable via `EBPF_MAX_INSTS`)
- **Max Helpers**: 8192 (configurable)
- **Thread Safety**: Compilation protected by spinlocks

### Performance Tips

1. **Use JIT Compilation**: Always prefer JIT over interpreter
2. **Enable Helper Inlining**: Significant performance boost
3. **Use AOT for Production**: Eliminate runtime compilation
4. **Batch Operations**: Reduce VM creation/destruction overhead
5. **Profile First**: Identify bottlenecks before optimization

## Integration Guide

### Basic Usage Example

```c
#include <ebpf-vm.h>

// eBPF program that returns packet length
uint8_t code[] = {
    0xb7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // r0 = 0
    0x95, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // exit
};

int main() {
    struct ebpf_vm *vm = ebpf_create("llvm");
    char *errmsg;
    
    if (ebpf_load(vm, code, sizeof(code), &errmsg) < 0) {
        fprintf(stderr, "Load failed: %s\n", errmsg);
        free(errmsg);
        return 1;
    }
    
    // JIT compile
    ebpf_jit_fn fn = ebpf_compile(vm, &errmsg);
    if (!fn) {
        fprintf(stderr, "Compile failed: %s\n", errmsg);
        free(errmsg);
        return 1;
    }
    
    // Execute
    uint8_t packet[64] = {0};
    int64_t result = fn(packet, sizeof(packet));
    printf("Result: %ld\n", result);
    
    ebpf_destroy(vm);
    return 0;
}
```

## Development Guide

### Testing

From the repository root, run the patching tests and the standalone VM suite.

```sh
cargo test --manifest-path vm/vm-core/Cargo.toml
ctest --test-dir build-vm --output-on-failure
```

### Debugging

Enable debug output:
```bash
# Set environment variables
export BPFTIME_LOG_LEVEL=DEBUG
export LLVM_JIT_DUMP_IR=1  # Dump LLVM IR

# Run with debug symbols
cmake -DCMAKE_BUILD_TYPE=Debug ..
```
