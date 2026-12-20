# bpftime Attach System

The attach system in bpftime provides a modular framework for attaching eBPF programs to various event sources in userspace. It supports multiple attachment types including function probes (uprobes), syscall tracing, and specialized attachments like CUDA kernel instrumentation.

## Architecture Overview

### Core Design Principles

1. **Modular Design**: Each attach type is implemented as a separate module inheriting from `base_attach_impl`
2. **Unified Interface**: All attach implementations follow the same interface pattern for consistency
3. **Extensibility**: New attach types can be easily added by implementing the base interface
4. **Cross-Process Support**: Attach points can be shared across processes using shared memory

### Component Structure

```
attach/
├── base_attach_impl/           # Base interface and common functionality
├── frida_uprobe_attach_impl/   # Function instrumentation using Frida
├── syscall_trace_attach_impl/  # System call tracing (Frida trampoline events)
├── trap_uprobe_attach_impl/    # Breakpoint + SIGTRAP based uprobe backend
├── nv_attach_impl/             # CUDA/GPU kernel instrumentation
├── perf_event_attach_impl/     # Software perf_event sampling (Frida/Capstone-free), linked by syscall-server
├── simple_attach_impl/         # Simplified attach wrapper
└── text_segment_transformer/   # Frida/libc binary rewriting only (no seccomp)
```

The two syscall interception mechanisms are intentionally separate and
mutually exclusive (selected at runtime):

- **text_segment_transformer** rewrites libc/syscall instructions in the
  process entry path (Frida). It must run before the agent and therefore stays
  a standalone injected shared object. It contains no seccomp code.
- The **seccomp user-notification tracer** lives in
  `syscall-server/` (see `seccomp_notifier.cpp` and
  `seccomp_tracer.hpp`). Gated by `BPFTIME_GO_SECCOMP`, it installs a kernel
  seccomp user-notification filter that also catches runtimes (e.g. Go) which
  issue raw syscall instructions and bypass libc. Its raw syscall helper lives
  in the Frida/Capstone-free `perf_event_attach_impl` backend
  (`raw_syscall.hpp`), which `syscall-server/` links.

The syscall server (`syscall-server/`) owns this seccomp hook and uses
the same tracer for its no-agent rootless path. The software perf-event
sampler draining PERF_TYPE_SOFTWARE rings from the server epoll loop also
lives in `perf_event_attach_impl/`; it starts no thread and links neither
Frida nor Capstone.

## Base Interface

The `base_attach_impl` class defines the core interface that all attach implementations must follow:

```cpp
class base_attach_impl {
public:
    // Detach an attachment by ID
    virtual int detach_by_id(int id) = 0;
    
    // Create attachment with eBPF callback
    virtual int create_attach_with_ebpf_callback(
        ebpf_run_callback &&cb, 
        const attach_private_data &private_data,
        int attach_type) = 0;
    
    // Register custom helper functions
    virtual void register_custom_helpers(
        ebpf_helper_register_callback register_callback);
    
    // Call attach-specific functionality
    virtual void *call_attach_specific_function(
        const std::string &name, void *data);
};
```

### Key Types

- **`ebpf_run_callback`**: Function that executes eBPF program with prepared context
- **`attach_private_data`**: Base class for attach-specific configuration data
- **`override_return_set_callback`**: Thread-local callback for modifying return values

## Attach Implementations

### 1. Frida Uprobe Attach (`frida_uprobe_attach_impl`)

Provides dynamic function instrumentation using Frida-gum framework.

**Features:**
- Function entry probes (uprobe)
- Function return probes (uretprobe)
- Override probes (modify function behavior)
- Function replacement (ureplace)

**Attach Types:**
- `ATTACH_UPROBE` (6): Execute at function entry
- `ATTACH_URETPROBE` (7): Execute at function return
- `ATTACH_UPROBE_OVERRIDE` (1008): Override function behavior
- `ATTACH_UREPLACE` (1009): Replace function entirely

**Key Components:**
- Register state capture via `pt_regs`
- Multiple callback types for different probe scenarios
- Thread-local CPU context management

### 2. Syscall Trace Attach (`syscall_trace_attach_impl`)

Intercepts and traces system calls without kernel support.

**Features:**
- Trace syscall entry and exit
- Per-syscall or global callbacks
- Minimal performance overhead

**Key Components:**
- `trace_event_raw_sys_enter/exit`: eBPF-compatible event structures
- Syscall dispatcher with up to 512 syscall slots
- Integration with text segment transformer for interception

**Workflow:**
1. Text segment transformer hooks syscall instructions
2. Hooks redirect to `dispatch_syscall`
3. Dispatcher calls registered eBPF programs
4. Original syscall executed if not overridden

### 3. CUDA Attach (`nv_attach_impl`)

Instruments CUDA kernels and GPU operations (Linux only).

**Features:**
- Memory operation capture
- Kernel function probes/retprobes
- PTX code transformation
- eBPF-to-PTX compilation

**Attach Types:**
- `ATTACH_CUDA_PROBE` (8): CUDA kernel entry
- `ATTACH_CUDA_RETPROBE` (9): CUDA kernel exit

**Implementation:**
1. Intercepts CUDA runtime APIs
2. Extracts and modifies PTX code
3. Injects eBPF programs as PTX
4. Recompiles and loads modified kernels

### 4. Simple Attach (`simple_attach_impl`)

Wrapper providing simplified attach interface for custom event sources.

**Features:**
- Single callback model
- String-based configuration
- Easy integration for new event types

**Use Case:**
Ideal for prototyping new attach types or simple event sources that don't require complex context preparation.

## Private Data System

Each attach type defines its own `attach_private_data` subclass:

```cpp
struct attach_private_data {
    virtual int initialize_from_string(const std::string_view &sv);
    virtual std::string to_string() const;
};
```

Examples:
- `uprobe_attach_private_data`: Function address, offset, module info (shared by all uprobe backends)
- `syscall_trace_private_data`: Syscall number, entry/exit flag
- `nv_attach_private_data`: Kernel name, attach type

## Helper Functions

Attach implementations can register custom helper functions:

```cpp
// Global helpers available to all attach types
bpftime_set_retval()      // Set function return value
bpftime_override_return()  // Override with specific value

// Attach-specific helpers registered via register_custom_helpers()
```

## Thread Safety

- Each attach implementation manages its own synchronization
- Thread-local storage for per-thread state (e.g., override callbacks)
- Shared memory operations are atomic where necessary

## Adding New Attach Types

1. Create new directory under `attach/`
2. Inherit from `base_attach_impl`
3. Implement required virtual methods
4. Define custom `attach_private_data` if needed
5. Add to `CMakeLists.txt`
6. Register attach type IDs in runtime

## Platform Support

- **Linux**: All attach types supported
- **macOS**: Limited to Frida-based attachments
- **Windows**: Not currently supported

Special requirements:
- CUDA attach requires NVIDIA GPU and CUDA toolkit
- Syscall trace requires text segment modification permissions
- Some features may require root/elevated privileges

## Performance Considerations

1. **Frida Uprobe**: ~10-100ns overhead per probe
2. **Syscall Trace**: Minimal overhead for untraced syscalls
3. **CUDA Attach**: Overhead varies with kernel complexity
4. **Simple Attach**: Depends on callback implementation

## Integration with Runtime

The attach system integrates with the bpftime runtime through:
- Handler manager for object lifecycle
- Shared memory for cross-process access
- VM interface for eBPF program execution
- Helper function registration system
## Rootless dependency boundary (mandatory)

The rootless seccomp USER_NOTIF capture does NOT live here anymore. It moved
into `syscall-server`, which is fully independent of this directory.
This `attach/` tree keeps the in-process uprobe text-segment backend
(frida/capstone) and the syscall-trace attach implementation. Components here
may include neutral contract headers from `runtime/include/` (downward
dependency only); they must not be referenced by `syscall-server`.
Do not add a new shared object under `attach/` without explicit user approval.

See the rootless dependency boundary section of
`syscall-server/README.md` for the full rule and gates.

### Setup comparison for the Rust C boundary

`benchmark/attach_setup.cpp` compares merge-base `68edd4e` headers with the
current archive in one executable, checking that both resolve the same internal
symbol. Intel Core Ultra 9 285K, 24 cores, Linux x86_64, release build, nine
alternating pairs: 2,000 module-offset lookups and 200 internal-symbol lookups
per sample. Median microseconds per lookup (min–max):

| Setup operation | Base | Rust C boundary |
| --- | --- | --- |
| Module offset | 86.483 (86.249–90.992) | 34.899 (34.736–35.016) |
| Internal ELF symbol | 11.133 (11.014–11.398) | 25.599 (25.370–25.863) |

The symbol fallback regresses by 14.467 microseconds; no hot-path speedup is
claimed. These measure warm setup lookups, not end-to-end attachment latency.
Reproduce after a release build (system spdlog/fmt headers and library):

```sh
benchdir=$(mktemp -d)
git show 68edd4e:attach/base_attach_impl/proc_maps_utils.hpp > "$benchdir/proc_maps_utils.hpp"
git show 68edd4e:attach/base_attach_impl/uprobe_attach_utils.hpp > "$benchdir/uprobe_attach_utils.hpp"
c++ -std=c++20 -O3 -DNDEBUG -DSPDLOG_NO_EXCEPTIONS -DSPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_OFF -DSPDLOG_FMT_EXTERNAL -I"$benchdir" -Ibuild/attach/generated benchmark/attach_setup.cpp build/attach/rust-target/release/libbpftime_attach_rs.a -ldl -lfmt -o "$benchdir/bench"
"$benchdir/bench" # CSV: repetition,current(0=base/1=current),operation(0=offset/1=symbol),ns
```
