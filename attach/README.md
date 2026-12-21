# bpftime Attach System

The attach system in bpftime provides a modular framework for attaching eBPF programs to various event sources in userspace. It supports multiple attachment types including function probes (uprobes), syscall tracing, and specialized attachments like CUDA kernel instrumentation.

## Architecture Overview

### Core Design Principles

1. **Modular Design**: A backend registers `bpftime_attach_ops` directly or through the `base_attach_impl` adapter.
2. **Unified Interface**: All attach implementations follow the same interface pattern for consistency
3. **Extensibility**: New attach types can be easily added by implementing the base interface
4. **Cross-Process Support**: Attach points can be shared across processes using shared memory

### Component Structure

```
attach/
├── common/                    # Shared ABI, raw Linux calls, maps and ELF lookup
├── uprobe/                    # Linux loader resolution for Frida and Trap
├── base_attach_impl/           # Base interface and common functionality
├── frida_uprobe_attach_impl/   # Function instrumentation using Frida
├── inline_hook_attach_impl/    # Linux inline probes using the native callback ABI
├── syscall_trace_attach_impl/  # System call tracing (Frida trampoline events)
├── trap_uprobe_attach_impl/    # Breakpoint + SIGTRAP based uprobe backend
├── nv_attach_impl/             # CUDA/GPU kernel instrumentation
├── perf_event_attach_impl/     # Software perf_event sampling (Frida/Capstone-free), linked by syscall-server
├── simple_attach_impl/         # Simplified attach wrapper
└── text_segment_transformer/   # Frida/libc binary rewriting only (no seccomp)
```

The root Rust workspace owns the release profile and lockfile. Each backend
builds independently. The selected probe supplies the registration entry
point at link time. Inline hooks use the maps scanner directly and do not
link the loader resolver.

The two syscall interception mechanisms are intentionally separate and
mutually exclusive (selected at runtime):

- **text_segment_transformer** rewrites libc/syscall instructions in the
  process entry path (Frida). It must run before the agent and therefore stays
  a standalone injected shared object. It contains no seccomp code.
- The **seccomp user-notification tracer** lives in
  `syscall-server/` (see `src/seccomp_notifier.rs` and
  `src/rootless_agent.rs`). Gated by `BPFTIME_GO_SECCOMP`, it installs a kernel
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

### Optional Linux inline probes

On Linux x86-64 and AArch64, prepare the pinned dependencies before the
offline build and configure a fresh build directory.

```sh
git submodule update --init third_party/bpftime-inline-hook
cargo fetch --locked --manifest-path third_party/bpftime-inline-hook/Cargo.toml
cmake -S . -B build-inline -DBPFTIME_ENABLE_INLINE_HOOK=ON -DBPFTIME_ENABLE_FRIDA=OFF
```

The default build is unchanged. With inline probes, uBPF is the default
VM to avoid the static LLVM compression
dependencies. Explicit `BPFTIME_LLVM_JIT` selections still take precedence.

Use preload at process startup. This build supports `load`, `start` and
resident refresh. Remote injection, the static executable loader and the
syscall transformer require the default build. The inline library can also load
after startup with the default static TLS reservation. The build applies
`late-load.patch` to the pinned dependency in the build directory. Each of
the 64 thread-local return frames stores the return address and a site index.
The pending return pins that site until the callback finishes. On x86-64
the extended register save area uses 2688 bytes of aligned call stack.

The `no_std` backend registers all four probe types through
`bpftime_inline_hook_register`. Targets accept a decimal address,
`module:decimal_file_offset` or `module:symbol`. An empty module denotes
the main executable. Both `self` and the current numeric PID work in
`/proc/<pid>/map_files/<range>`. Keep modules mapped through reclamation.
The backend shares one patch per address
(64 sites and 1024 links per process). Links run in registration order.
An explicit override, including zero, skips the original and return probe.
A successful replacement supplies its program result. Each callback sees
a fresh register snapshot. The backend does not save or restore `errno`, so
changes made by a callback are visible to the caller.

First attachment tries `IH_LIVE`. After landing pads, x86-64 needs an aligned
eight-byte instruction and AArch64 needs a NOP or direct branch. Only set
`BPFTIME_INLINE_HOOK_QUIESCENT=1` when **all** executions of each affected
page are excluded during patching, including later attachments. This permits
retrying an unsupported live window with `IH_QUIESCENT`. For example, run
the existing malloc loader, then start its single-threaded client with
`BPFTIME_INLINE_HOOK_QUIESCENT=1 LD_PRELOAD=build-inline/agent/libbpftime-agent.so example/malloc/victim`.
Never infer quiescence from a failed live patch.

Adding a link to an active site publishes it without waiting for readers.
After a successful fork preparation, the child retains only the calling
thread's active reader. If preparation times out, the child skips callbacks.
Active callbacks make detach return `-EBUSY` for retry. The last successful
detach disables the site and reattachment reuses it. Only call
`bpftime_inline_hook_reclaim_quiescent()` after detaching all links and
excluding all target-page execution, parked calls, signal handlers and
pending returns. Otherwise leave the sites resident. Final context destruction
drains its callbacks without unmapping code. A callback can destroy its
own context. Retired links become reusable once readers drain, without
requiring page reclamation.

Entry-only calls reserve no return frame. Adding a leave probe enables
return tracking without repatching. Nonlocal unwinding through a pending
return probe is unsupported. On x86, active shadow stacks prevent installing
return probes.
See the [integration limits](../third_party/bpftime-inline-hook/docs/bpftime-integration.md).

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
