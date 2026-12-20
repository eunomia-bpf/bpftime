# bpftime Virtual Machine (VM) Architecture

The bpftime VM subsystem provides a high-performance, modular framework for executing eBPF programs in userspace. It features multiple execution backends, advanced optimization capabilities, and seamless integration with the bpftime runtime system.

## Architecture Overview

The VM subsystem employs a layered architecture with clean abstractions:

```
┌─────────────────────────────────────────────────────────────┐
│                      External Consumers                     │
├─────────────────────────────────────────────────────────────┤
│                  VM Core API (C Interface)                  │
│                 (vm-core/include/ebpf-vm.h)                 │
├─────────────────────────────────────────────────────────────┤
│              Compatibility Layer (C Interface)              │
│             (compat/include/bpftime_vm_compat.h)            │
├─────────────┬─────────────────┬─────────────────────────────┤
│  LLVM JIT   │   uBPF Backend  │   Future Backends...        │
│  Backend    │                 │                              │
└─────────────┴─────────────────┴─────────────────────────────┘
```
See [example/main.cpp](example/main.cpp) for how to use it.

## Build

Build the vm only:

```sh
make build-llvm # build llvm backend
make build-ubpf # build ubpf backend
```

see [llvm-jit/README.md](llvm-jit/README.md) for how to use the LLVM JIT backend.

You can also build the llvm JIT/AOT for eBPF as a standalone library in it's own directory:

```sh
sudo apt install llvm-15-dev
cd llvm-jit
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target all -j
```

You can see the cli for how to use [AOT compile](cli/README.md).

see [ubpf-vm/README.md](ubpf-vm/README.md)

## cli for VM only.

A tool for loading and running eBPF programs in the VM only.

```console
$ bpftime-cli
Usage: build/vm/cli/bpftime-cli <path to ebpf instructions> [path to memory for the ebpf program]
```

See [cli](cli/README.md) for more details. Since cli is dependent on libbpf for loading eBPF programs, you need to compile it from the project root:

```sh
make release-with-llvm-jit
```

See [.github/workflows/test-aot-cli.yml](../.github/workflows/test-aot-cli.yml) for more details.

## Components

### 1. VM Core (`vm-core/`)

The VM core provides the primary C API interface for external consumers. It acts as a thin wrapper that delegates to the compatibility layer while maintaining a stable C ABI.

**Key Files:**
- `include/ebpf-vm.h` - Main C API header
- `src/ebpf-vm.c` - API implementation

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

The core dispatches through the C operations table in
[`bpftime_vm_compat.h`](compat/include/bpftime_vm_compat.h).
The uBPF adapter is C11. The LLVM adapter keeps its C++ implementation private.

**Key Features:**
- Pluggable VM backends
- Unified error handling
- Helper function management
- LDDW (Load Double Word) instruction support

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

### 4. uBPF Backend (`compat/ubpf-vm/`)

Lightweight interpreter and basic JIT backend based on the uBPF project.

**Features:**
- Simple interpreter mode
- Basic JIT compilation
- Lower memory footprint
- Compatibility fallback

**Limitations:**
- Helper function ID remapping (uBPF supports only 64 helpers)
- Less optimization compared to LLVM backend
- No GPU support

## Backend registration

Each backend registers a static `bpftime_vm_ops` table from a constructor.
The core holds up to eight tables. Registering the same name replaces its
entry for future instances. Each VM keeps its original table until destruction.
Use an explicit backend name. An unavailable name returns `NULL`.

## VM Backends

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

Pre-compile eBPF programs to ELF objects:

```cpp
// Generate AOT compiled bytecode
auto aot_bytecode = bpftime::compile_llvm_aot(vm, false);

// Save to file for deployment
std::ofstream out("program.o", std::ios::binary);
out.write((char*)aot_bytecode.data(), aot_bytecode.size());
```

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

### Adding a New VM Backend

1. Embed `struct ebpf_vm` as the first member of the backend state. The
   factory allocates that state and the destroy callback frees it.
2. Populate a static operations table and call `bpftime_register_vm_factory`
   from a constructor. Leave unsupported optional callbacks null.
3. Link the backend object directly or retain the archive with
   `--whole-archive` or `-force_load` so its constructor runs.

### Testing

Run VM tests:
```bash
# Run conformance tests
./build/vm/test/test_conformance

# Run specific backend tests
./build/vm/llvm-jit/test/test_llvm_jit

# Run benchmark tests
./build/vm/benchmark/vm_benchmark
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
