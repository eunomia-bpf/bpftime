# bpftime Runtime

The bpftime runtime is the core component that provides a high-performance userspace eBPF execution environment. It enables running eBPF programs in userspace with up to 10x better performance than kernel eBPF for certain operations, while maintaining compatibility with existing eBPF toolchains.

## Architecture Overview

The runtime implements a sophisticated shared memory architecture using Boost.Interprocess to enable zero-copy IPC between processes. At its core is a handler pattern that manages all eBPF objects (programs, maps, links) through a consistent interface.

### Key Architectural Components

1. **Shared Memory Management** (`bpftime_shm.cpp`, `bpftime_shm_internal.cpp`)
   - Central registry in shared memory for cross-process object sharing
   - File descriptor abstraction maintaining kernel compatibility
   - JSON import/export for persistence and debugging

2. **Handler System** (`src/handler/`)
   - `handler_manager`: Central registry managing all eBPF objects
   - Type-specific handlers: `prog_handler`, `map_handler`, `link_handler`, `perf_event_handler`
   - Uses `std::variant` for type-safe polymorphic storage

3. **VM Integration** (`bpftime_prog.cpp`)
   - Abstracts multiple VM backends (LLVM JIT, ubpf interpreter)
   - Helper function registration and management
   - Cross-platform execution support

## Implementation Details

### Startup configuration

`bpftime_config.hpp` defines process-local `agent_bootstrap_config` in `.bss`
for pre-SHM admission, SHM naming, explicit log output, rootless seccomp, host
procfs, and task TLS offset, without retaining `getenv` pointers. Shared
settings continue to use `runtime_config` through
`bpftime_get_runtime_config()` (`bpftime_runtime_config_v2` in SHM) without an
extra local copy.

### Core APIs (`include/bpftime.hpp`)

The main runtime API provides C interfaces for:
- Program lifecycle: `bpftime_progs_create()`, program execution
- Map operations: `bpftime_maps_create()`, lookup/update/delete
- Event attachment: `bpftime_uprobe_create()`, `bpftime_link_create()`
- Shared memory: `bpftime_initialize_global_shm()`, JSON import/export

Userspace tail calls retain a caller-supplied context larger than 64 bytes,
including the remaining extent of an interior alias. Targets share that memory,
so their context writes reach the caller. Short contexts retain the 64-byte
zero-padded copy; program-built replacement contexts retain their 64-byte copy.

### BPF Maps Implementation (`src/bpf_map/`)

The runtime provides a comprehensive set of BPF map types organized into three categories:

#### Userspace Maps (`userspace/`)
Pure userspace implementations optimized for performance:
- **Basic maps**: array, preallocated fixed-slot hash (`HASH`, `LRU_HASH`)
- **Per-CPU maps**: per-cpu array/hash with CPU affinity
- **Specialized structures**: ringbuf, queue, stack, bloom filter
- **Advanced types**: LPM trie, LRU hash, prog array, stack trace
- **Map-in-maps**: array of maps. Array-of-maps updates accept `BPF_ANY`;
  nonzero update flags return `EINVAL` before changing the stored inner map.

`LRU_PERCPU_HASH` uses a shared key set with per-CPU values, each rounded to
8 bytes for every possible CPU. Helpers access the current CPU; syscalls
transfer the complete value vector. Lookup remains lock-free, and insertion
into a full map scans preallocated recency metadata and evicts a cold key
under an existing write stripe. Storage is allocated at map creation. The
common-LRU mode is supported; `BPF_F_NO_COMMON_LRU` returns `EOPNOTSUPP`,
and `BPF_F_NO_PREALLOC` returns the kernel `ENOTSUPP` value (524).
Syscall read/write restrictions are enforced while helpers retain program
access. Creation validates padded value and storage dimensions.
`LRU_HASH` shares the same preallocated fixed-slot table: lookup is
lock-free, writes take the 64-way striped recovering mutexes, and a full
map evicts the coldest key from per-slot recency metadata without any
dynamic shared-memory allocation or a global lock.

Key features:
- Zero-copy operations via shared memory
- Custom optimizations (fixed-size hash tables, per-CPU structures)
- Extended operations (push/pop/peek for queues/stacks)

#### Map Creation Flag Semantics
`BPF_F_RDONLY` and `BPF_F_WRONLY` restrict **fd-based syscall** operations (`from_syscall == true`) uniformly across all map backends at the `bpf_map_handler` boundary, failing with `EPERM`:
- `BPF_F_RDONLY` rejects `update`, `delete`, `push`, `pop`, and `lookup_and_delete`.
- `BPF_F_WRONLY` rejects `lookup`, `get_next_key`, `peek`, `pop`, and `lookup_and_delete`.

**BPF-program helper access (`from_syscall == false`) is unrestricted** by `BPF_F_RDONLY` / `BPF_F_WRONLY`. The separate program-side flags (`BPF_F_RDONLY_PROG` / `BPF_F_WRONLY_PROG`) are not currently enforced on the BPF-program helper path.

#### Shared Maps (`shared/`)
Bridge between kernel and userspace eBPF programs:
- Array, hash, per-CPU array, perf event array
- Delegate operations to kernel via BPF syscalls
- Enable data sharing between kernel and userspace contexts

#### GPU Maps (`gpu/`)
CUDA-accelerated maps for GPU workloads:
- GPU array and ringbuf implementations
- Cross-process GPU memory sharing via `CUipcMemHandle`
- Per-thread GPU buffer support

### Handler Implementation Pattern

All handlers follow a consistent pattern:

```cpp
class handler {
    // Core operations
    int create(args...);
    void destroy();
    
    // Type-specific operations
    // e.g., for maps: lookup, update, delete
    // e.g., for progs: load, execute
};
```

Handlers are stored in a global `handler_variant_vector` in shared memory, indexed by file descriptor for kernel compatibility.

### Attach Mechanisms (`src/attach/`)

The runtime supports various eBPF program attachment types:
- **Uprobe/uretprobe**: Function entry/exit hooking via Frida
- **Syscall tracing**: System call interception
- **Custom events**: Extensible for new event sources (e.g., CUDA)

### Agent and Syscall Server

#### Agent (`agent/agent.cpp`)
- Library injected into target processes
- Intercepts eBPF-related system calls
- Redirects to userspace runtime or kernel as configured

#### Syscall Server (top-level `syscall-server/`, moved out of `runtime/`)
- Standalone process managing eBPF operations
- Handles syscall redirection from agents
- Provides compatibility layer for existing eBPF tools

## Memory Model

### Shared Memory Layout
```
Global Shared Memory (bpftime_maps_shm)
├── handler_manager (central registry)
│   ├── prog_handlers
│   ├── map_handlers
│   ├── link_handlers
│   └── perf_event_handlers
├── Map data (varies by type)
├── Program bytecode
└── Runtime configuration
```

### Synchronization
- Boost interprocess mutexes for cross-process synchronization
- pthread spinlocks for high-performance map operations
- Lock-free designs where possible (e.g., simple array maps)

## Extension Points

### Adding New Map Types
1. Implement the map interface in `src/bpf_map/userspace/`
2. Register in `bpf_map_handler::create_map_impl()`
3. Add type enum in `bpf_map_type`

### Adding New Attach Types
1. Implement attach mechanism in `attach/` directory
2. Register in attach context
3. Add helper functions if needed

### External Map Operations
Use `bpftime_register_map_ops()` to register custom map implementations without modifying core runtime.

## Build System

The runtime uses CMake with several build options:
- `BPFTIME_LLVM_JIT`: Enable LLVM JIT backend
- `BPFTIME_BUILD_WITH_LIBBPF`: Kernel map sharing

## Testing

### Unit Tests (`unit-test/`)
- Comprehensive tests for maps, programs, attachments
- Shared memory operation tests
- Cross-platform compatibility tests

### Integration Tests (`test/`)
- End-to-end eBPF program execution
- Multi-process shared memory tests
- Performance benchmarks

## Maintenance Guide

### Common Issues and Solutions

1. **Shared Memory Corruption**
   - Check `BPFTIME_GLOBAL_SHM_NAME` environment variable
   - Use `bpftime_remove_global_shm()` to clean up
   - Export/import JSON for debugging
   - The segment is sized once at creation by `BPFTIME_SHM_MEMORY_MB` and
     cannot grow while other processes have it mapped; map/program creation
     on an exhausted segment fails with `-ENOMEM` (the log names the
     variable). Restart the syscall server with a larger value to retry.

2. **Map Operation Failures**
   - Verify map type compatibility
   - Check `should_lock` flag for thread safety
   - Ensure proper initialization order

3. **Program Loading Issues**
   - Validate bytecode with verifier
   - Check helper function registration
   - Verify VM backend availability

### PID namespace identity

`bpf_get_current_pid_tgid` normally reports the calling process and thread IDs.
Set `BPFTIME_HOST_PROCFS` to a procfs mount from the host PID namespace to
translate them to the first `NSpid` value in `self/status` and
`thread-self/status`. Missing or invalid entries retain the local ID. Each
thread caches the translation on its first call; later calls do no procfs I/O
or identity syscalls. A forked child refills the cache. If registering the
fork handler fails, each call resolves the identity directly instead.

`bpf_get_ns_current_pid_tgid` answers for the traced process's own PID
namespace: it compares `dev` and `ino` with `stat("/proc/self/ns/pid")`, read
once per process, and reports the namespace-local IDs, `getpid()` and
`gettid()`; the `BPFTIME_HOST_PROCFS` translation applies to
`bpf_get_current_pid_tgid` only. Any other namespace fails with `-EINVAL`
and zeroes the output, as in the kernel.

### Performance Optimization

1. **Map Selection**
   - Use fixed-size maps when possible
   - Consider per-CPU maps for high-contention scenarios
   - Leverage GPU maps for CUDA workloads

2. **VM Backend**
   - LLVM JIT for production performance
   - Interpreter for debugging/development

3. **Shared Memory**
   - Tune allocation sizes in `bpftime_shm_internal.hpp`

### Debugging Tools

1. **JSON Export/Import**
   
   See the bpftimetool usage in the tool dir.

2. **Logging**
   - Set `SPDLOG_LEVEL=debug` for detailed logs
   - Check handler allocation/deallocation
   - Monitor shared memory usage

3. **Tracing**
   - Use system tracing tools on agent library
   - Monitor syscall interception
   - Profile map operations

## NUMA node helper

On Linux x86-64, helper 42 (`bpf_get_numa_node_id`) queries the running CPU's
physical NUMA node by resolving `__vdso_getcpu` from `linux-vdso.so.1` once
during helper group registration (falling back to `syscall(SYS_getcpu, ...)` if
the vDSO symbol is unavailable). This uses the native vDSO without binding the
shared libraries to `getcpu@GLIBC_2.29` and returns zero on failure.

## Synthetic task helpers

`bpf_get_current_task` and `bpf_get_current_task_btf` return a pointer to a
fixed per-thread task region inside the calling thread's `bpftime_thread_ctx`
slot, with the no-BTF layout defined by the 128-byte `bpftime_task_struct` in
`runtime/include/bpftime_thread_ctx.hpp`. Each thread owns one slot of a
pre-zeroed 4,096-slot demand-paged `.bss` pool; the task region is 64 KiB per
slot (the same envelope the previous heap allocation used), so the deepest
host `task_struct` field we write still fits
(`runtime/src/bpftime_thread_ctx.cpp`). The pool is zero on disk and lazily
paged, and free
of `mmap`, heap allocation, and hot-path locks. The first call binds through
one `pthread_key`; a lock-free ABA-tagged freelist returns the slot zeroed on
thread exit, and exhaustion fails open with a `0` return. An independent
static-TLS reentrancy guard stays outside the pool.

The BTF decision is one shared function,
`bpftime_resolve_current_task_btf_layout()`, used by both the syscall server
and the runtime. It reads `/sys/kernel/btf/vmlinux` through raw syscalls and
parses it in memory, selecting the host layout only when the file is readable,
parses, and every written offset fits inside the 64 KiB slot. The syscall
server passes the host BTF through when that decision selects it and otherwise
serves a synthetic BTF whose `task_struct` matches `bpftime_task_struct`
byte-for-byte; the runtime writes `pid`/`tgid` and the thread pointer
(`thread.fsbase` on x86-64, `thread.uw.tp_value` on arm64) at that same
decision's offsets inside the fixed slot, so the advertised BTF always matches
the bytes a BPF consumer reads. `BPFTIME_BTF_PATH` keeps its existing explicit
override, and `BPFTIME_SYSTEM_ANALYSIS_TPBASE_OFFSET` may relocate only the
thread-pointer slot without changing which BTF is served. `bpf_seq_write` is
registered but returns `-EOPNOTSUPP` in userspace.

## Host memory access safety (probe read/write backends)

All BPF helpers that dereference a host-supplied pointer converge on a single
choke point, `bpftime_probe_read` / `bpftime_probe_write` in
`runtime/src/bpf_helper.cpp`. Unlike kernel eBPF, the userspace runtime has no
hardware `copy_from_user_nofault` boundary: the target address is directly
addressable, so an invalid pointer raises a regular `SIGSEGV` in the host
process. The backend selected at this choke point is therefore a host-safety
boundary, not an implementation detail.

### Backends

| Backend | Build selection | Fault behavior | Cost class |
| --- | --- | --- | --- |
| Unprotected `memcpy` | `ENABLE_PROBE_READ_CHECK=OFF` / `ENABLE_PROBE_WRITE_CHECK=OFF` | Host `SIGSEGV` on any invalid pointer | Plain memory copy, no syscalls |
| No-fault syscall copy | `ENABLE_PROBE_READ_CHECK=ON` (default), write check likewise ON | `-EFAULT`, host survives | One `process_vm_readv`/`process_vm_writev` per call |

A scoped signal-recovery backend (SIGSEGV caught only inside a protected-copy
window, returning `-EFAULT` via `siglongjmp`) remains under review in #702;
it must satisfy the semantics below before becoming selectable. An earlier
bounded stack snapshot experiment (#746) was closed after design review and
is not part of the backend selection.

### Required semantics for every safe backend

1. Invalid, unmapped, stale-mapped, and non-canonical addresses return
   `-EFAULT`; the host process and its other threads continue.
2. Host signal dispositions are preserved. A signal-recovery backend may
   install a handler only while a thread is inside a protected-copy window
   marked in thread-local state; any fault outside the window is delivered to
   the previous handler instead of being swallowed. A helper must never leave
   a process-wide handler installed after returning.
3. Small-stack environments (coroutines/fibers using small alternate stacks)
   require an explicit `sigaltstack` so the signal frame can be delivered;
   otherwise the kernel kills the thread before the handler runs.
4. Write-side checks follow the same rules via `process_vm_writev`; an
   unchecked write path is the same explicit opt-in category as unchecked
   reads.
5. When capture or initialization fails, the helper degrades to the
   compile-time safe backend or returns `-EFAULT`; it never falls back to
   unchecked `memcpy`.

### Selection and default policy

- Shipping builds keep a safe backend by default. The unchecked `memcpy`
  backend is reserved for benchmark configurations and must be a deliberate
  configure-time choice.
- The no-fault syscall backend is the conservative default: it takes no
  dependency on Frida and does not alter process signal handling.
- Frame-pointer-only pre-checks (PC LPM trie and frame-pointer walks) are an
  optimization, not a safety mechanism: they do not validate stack or
  frame-pointer addresses, including stale frames left by coroutine stack
  switches. Safety must come from the copy backend.

### Event-scoped read-ahead window

With the no-fault syscall backend, an optional thread-local, event-scoped
read-ahead window (`probe_read_ahead_window` in `bpf_helper.cpp`) collapses
repeated adjacent/overlapping small reads inside one attach callback into a
single page-clamped `process_vm_readv`; subsequent reads are served from the
window by `memcpy`. It is active only while an attach callback is running
(`current_thread_attach_callback_depth > 0`) and is bound to an event
generation, so it can never satisfy a read from a previous event. It installs
no signal handler, no BPF instruction, and no caller-facing API, and the
out-of-event exact-read path keeps one syscall.

`BPFTIME_PROBE_READ_WINDOW_BYTES` sets 0–512 bytes (default 512; 0 disables caching).
The window lives in static TLS, so 512 bytes is also its upper bound.
`BPFTIME_PROBE_READ_LOOKBEHIND_BYTES` sets lookbehind (default 64, capped at window size;
0 selects forward reads). Descending reads automatically bias the window backward.

Two deliberate, documented contracts apply while the window is active:

1. **Coherence (source freshness).** Reads within one event observe one coherent
   snapshot. A store that does not go through `bpf_probe_write_user` (another
   thread, or a direct BPF map-pointer write) becomes visible only at the next
   event. This matches the probe model where the callback runs synchronously on
   the hooked thread and the profiled target code is not running concurrently.
2. **Destination trust.** Source-address fault isolation is unchanged: a bad
   source still returns `-EFAULT` via the kernel, and the out-of-event exact
   path keeps a fully fault-safe destination. A read that fills the window
   lands the requested bytes in the destination through the same
   `process_vm_readv`, so an invalid destination returns `-EFAULT` there as
   well. A read served from the window (a hit) writes the BPF program's own
   destination buffer with `memcpy`; the verifier requires that buffer to be a
   valid, sufficiently large stack/map buffer. In builds with the verifier
   disabled, an intentionally invalid destination on a window hit is therefore
   a trusted-buffer contract violation that raises a host `SIGSEGV`, rather
   than `-EFAULT`; both cases are pinned by regression tests. Destination
   fault isolation on window hits is tracked in #838.

### Build-time sanitizer precondition

A safe probe backend cannot save a host that crashes inside an injected
sanitizer before any helper runs. Two build-time requirements are therefore
independent of the backend selected above (enforced in #820):

- Preload `libasan` only when the build carries a matching GCC-libasan
  `NEEDED` entry. An unconditional `LD_PRELOAD` of an unmatched sanitizer
  crashes even an empty program with an AddressSanitizer `SIGSEGV`.
- Keep the LLVM package's advertised compile definitions. Without them the
  `llvm::Function` layout assumed by the build does not match the installed
  library, which corrupts the heap during JIT setup.

These are build/CI preconditions, not probe-backend choices: selecting a
no-fault copy backend does not substitute for a matching sanitizer and
toolchain configuration.

### Test surface

- `runtime/unit-test/test_probe.cpp`: valid, unmapped, and stale pointers;
  cross-thread `SIGSEGV` delivery; handler replacement and default handler.
- `runtime/unit-test/test_shm_allocation_failure.cpp`: host exit status and
  default stdio silence under allocation failure.
- Signal-recovery backends additionally cover repeated recovery,
  non-canonical addresses, signal-mask restoration, initialization fallback,
  and unrelated `SIGSEGV` retaining fatal default behavior.

## Rootless dependency boundary (mandatory)

`syscall-server` owns the rootless seccomp USER_NOTIF capture and the
fake-kernel syscall emulation in one self-contained shared object. It MUST NOT
include, link, or reach through a function slot into anything under `attach/`
(frida, capstone, text-segment transformer, attach implementations). The only
outward seams are kernel-ABI-style C signatures and the seccomp USER_NOTIF
kernel interface. Shared contracts live as neutral headers in
`runtime/include/` (e.g. `platform_utils.hpp`).

The full rule, the two mutually-exclusive interception paths, and the
boundary gates are recorded in the rootless dependency boundary sections of
this file and `attach/README.md`.

### Shared-library injection entry

`libbpftime-syscall-server.so` exports
`bpftime_syscall_server_main(const char *, int *)` for library injectors.
The entry selects resident policy `1` so notification workers retain their code.
It also refreshes configuration before the first explicit startup and runs the
existing environment-gated initializer on its caller thread. A launcher can load
with BPFTIME_GO_SECCOMP absent from the injected libc environment, restore its
real environment, then invoke the entry on the original startup thread before
application code runs. Workers are created before that thread's filter; later
application threads inherit it. An already-started runtime skips reinitialization.
The existing preload constructor keeps its startup behavior. Static launch still
requires bootstrap TLS/environment setup; static workload callback TLS remains a
separate host-process contract.

## Platform compatibility notes

This section collects the non-obvious constraints that keep the runtime
building and behaving correctly across Linux (glibc/musl, x86-64/arm64) and
macOS. Each item references the code location that enforces it.

### Constructor priorities and AddressSanitizer

VM backend self-registration lives in `vm/compat/llvm-vm/compat_llvm.cpp` and
uses a plain `__attribute__((constructor))`, **not** `constructor(0)`.
Priorities 0-100 are reserved by the toolchain (GCC emits
`-Wprio-ctor-dtor`). A reserved-priority constructor can run before the
AddressSanitizer interceptors finish installing their `real_memcpy`/real
function pointers, which trips `AddressSanitizer: CHECK failed
"((__interception::real_memcpy)) != (0)"` during process startup under
ASAN. The VM factory registry is a function-local static constructed on first
access and each backend registers under a distinct key, so default constructor
ordering is sufficient and nothing observes the registry before all
constructors have run. Do not reintroduce an explicit priority here.

### macOS `linux/bpf.h` shim

macOS has no `<linux/bpf.h>`. Apple builds add
`runtime/compat/darwin/include` to the include path only inside the `if(APPLE)` block
of `runtime/CMakeLists.txt`; Linux builds never see this directory and keep
using the genuine kernel header. The shim (`runtime/compat/darwin/include/linux/bpf.h`)
declares `BPF_MAP_TYPE_*` as unscoped **enum** constants rather than macros so
they cannot preprocessor-collide with the members of the project's own
`enum class bpf_map_type` in `bpftime_shm.hpp`. When adding a new kernel uapi
constant, mirror it in the shim with the same numeric value and keep the two in
sync; a missing constant is a compile error on macOS, not a silent divergence.

### Type strictness differences (libc++ vs libstdc++)

arm64 macOS uses libc++, which rejects `std::min`/`std::max` calls whose
operands are related but distinct integer types (e.g. `uint64_t` =
`unsigned long long` vs `size_t` = `unsigned long`), while libstdc++ accepts
them. Cast both operands to the same type explicitly at the call site instead
of relying on implicit conversion.

### MEMLOCK setup for userspace BPF loaders

In pure userspace mode, the syscall server acknowledges a valid current-process
`prlimit64` / native `setrlimit(RLIMIT_MEMLOCK)` request when the kernel denies it
with `EPERM`. bpftime maps use shared memory rather than kernel locked memory.
This lets unchanged loaders such as eCapture v2.12.0 continue past their infinite
MEMLOCK setup request. The server first invokes the kernel to validate the
request; malformed inputs retain their errors. It obtains any old-limit output
through a native query. Queries report the real limit, and a denied raise does
not increase actual `mlock` privileges. Requests the kernel accepts still take
effect normally. Other resources, foreign PIDs, disabled emulation and
`BPFTIME_RUN_WITH_KERNEL` retain native behavior. The Go seccomp filter diverts
only MEMLOCK resource requests for this compatibility path.

### Current cgroup identity

On Linux, `bpf_get_current_cgroup_id` resolves the cgroup-v2 path from
`/proc/self/cgroup` and the directory inode under `/sys/fs/cgroup` on its first
lookup. Its process-wide atomic snapshot is shared by threads and cleared in
the fork child. Unlike the kernel's per-call task lookup, moving the process or
one of its threads to another cgroup after publication leaves the parent using its old ID; a fork child or a new
executable resolves again. Concurrent cold lookups may race, with the first publication
winning. Unavailable/truncated procfs, an inaccessible cgroup directory or
unavailable fork reset returns zero; failed lookup is cached for that process image and reset in a fork child.
Warm calls perform no filesystem lookup, allocation or lock.

### Current-task identity fields

On Linux x86_64/AArch64, the existing task view used by
`bpf_get_current_task`/`bpf_get_current_task_btf` fills BTF-resolved 32-bit
`task_struct.pid` and `tgid` from the same host identity cache as
`bpf_get_current_pid_tgid`. The fields refresh after fork and match each thread;
the thread-pointer slot keeps its existing configuration and fallback behavior.
Identity offsets require host BTF. This view supplies identity and TLS metadata;
full task counters and socket/file producer contexts remain separate capabilities.
