# bpftime Runtime

The runtime supplies shared memory, userspace BPF maps, helpers and program
execution primitives to the top-level `agent/` and `syscall-server/`.
[`DECISIONS.md`](../DECISIONS.md) records the design decisions.

## Architecture and migration direction

The goal is **zero C++ in `runtime/`**: a safe `#![no_std]` Rust core with a
minimal generated C API, `bpftime_runtime_rs.h`. The same direction extends to
`agent/` and the uprobe components in `attach/`. Each Rust replacement deletes
the replaced C++ implementation and reduces hand-written code.

Data structures use preallocated, fixed-layout shared memory, mapped at setup
or map creation. Cross-process references use offsets or indices; OS fds,
mapping addresses and driver handles stay in process-local storage. Rust
operates on these flat regions without `alloc` or external dependencies.
The POSIX segment has a versioned header and 16 named roots with names up
to 63 bytes. Map payloads and arrays are anonymous. Only the exclusive
creator sizes the object. Every opener checks its size before mapping and
rejects an incomplete or incompatible header. During setup, allocation, release
and root publication wait on one mutex with dead-owner recovery on Linux.
Clients read published offsets without taking that lock. Callers must quiesce
readers before destroying a root and must never truncate a live mapping.
Use matching builds and a fresh SHM segment when layouts change; never
reinterpret an incompatible segment.

### Module layout and C ABI

Use `runtime/include/bpftime_shm.h` from C11 for SHM lifecycle, map, program,
link and probe operations. Initialize `bpftime_map_attr` with designated
fields and set `gpu_thread_count` to 1024 for the standard GPU configuration.
Register external map callbacks in each process with `bpftime_register_map_ops`.
The generated `bpftime_runtime_rs.h` declares backend hooks and raw buffer access.

Paths below are relative to the repository root.

| Path | Responsibility |
| --- | --- |
| `runtime/src/sys/` | Atomic SHM views, ABI errors, raw BPF calls, CPU/TLS and POSIX mapping setup |
| `runtime/src/shm/` | Handler slot selection and publication, link fd validation and ring reservations |
| `runtime/src/config.rs` | Bootstrap and runtime defaults, bounded environment parsing and validation |
| `runtime/src/map/` | `dispatch.rs` validates creation and selects backing storage. Each family has one implementation in `array.rs`, `hash.rs`, `lpm_trie.rs`, `ringbuf.rs`, `perf.rs`, `queue.rs`, `bloom_filter.rs`, `stack_trace.rs` |
| `runtime/src/prog/` | BPF helpers, program admission audits and LDDW map reference checks |
| `runtime/src/ffi.rs` | Sole Rust C ABI export surface and C descriptor layouts |
| `runtime/build.rs` | Scans only `src/ffi.rs` to generate `bpftime_runtime_rs.h` in the build directory via `BPFTIME_RS_HEADER_OUT` |

Internal module families and their submodules are `pub(crate)`; `ffi` is
private to the crate. The ABI is converging on high-level control/BPF-call APIs
and dynamic map/helper registration, rather than exposing map internals.
Existing per-map C symbols remain as thin compatibility shims until Rust owns
control state and dispatch. The generated header is not checked in.

Integration stays outside the core: event sources live in `attach/`, concrete
VM backends in `vm/`, kernel-user maps in `attach/kernel_user_map_impl/`, GPU
maps in their attach backends, ELF loading in `tools/object/`, and fuzzing in
`tools/fuzz/`. The syscall server owns syscall emulation and the fd/mmap
ledger; it must not depend on Frida/Capstone or reach into uprobe attachment.

## Compiler-native safety boundaries

Use compiler and linker guarantees rather than additional source/symbol
scanners:

- **No Rust heap:** `src/lib.rs` is `#![no_std]`, with no `extern crate alloc`
  and no dependencies. Allocating Rust types are unavailable to the crate.
  `no_std` alone does not prohibit foreign allocator calls.
- **Safe algorithms:** the target is `#[forbid(unsafe_code)]` on algorithm
  and business modules, with unavoidable FFI/raw SHM views isolated in minimal
  audited boundaries. Handler slots, ring geometry, program audits, map layouts
  and `prog::helpers::algorithms` enforce it. Map operations still use raw storage.
- **No reachable panic:** both Cargo profiles use `panic = "abort"`; the
  non-test `#[panic_handler]` calls the deliberately undefined
  `__bpftime_nostd_panic_forbidden`. A reachable Rust panic fails the final
  link instead of introducing an abort/unwind path into the host. This does
  not reject arbitrary foreign abort calls.
- **No libc escape hatch:** the target has zero `extern "C"` declarations
  for `printf`, `snprintf`, `malloc` or `atexit` in the `no_std` core. Without
  imports, direct calls fail compilation. Currently `prog/helpers.rs` still
  declares `printf`/`snprintf`; `no_std` does not make those calls safe.
- **Native build constraints:** use `-fvisibility=hidden` and exported-symbol
  version scripts for injected libraries, static `initial-exec` TLS, and
  compiler stack-frame bounds. These complement the Rust boundary; remaining
  C++ allocation/abort discipline still requires review. Exception removal
  uses `-fno-exceptions` where possible. The segment setup API still reports
  allocation and open failures through standard C++ exceptions.

## Concurrency and crash recovery

Read paths should remain lock-free wherever the structure allows it. Array,
bloom-filter and stack-trace fixed-slot maps use no map mutex; hash and LPM
lookups are lock-free. Per-CPU scratch access can still require the existing
virtual-CPU lease across a BPF execution and its nested tail calls.

Multi-writer variable-payload operations (hash write stripes, LPM updates,
ringbuf reservation, perf output and queue/stack operations) use
one self-healing policy in `src/shm/lock.rs`. The C++ facade calls the generated
ABI. Only `src/sys/lock.rs` touches pthread storage. Use matching builds and a
fresh segment for the new lock state. Darwin supports process sharing only.
Build unpublished state first, then
publish its index/head/state with one atomic step. On Linux `EOWNERDEAD`, mark the
mutex consistent and continue: a `SIGKILL` must not poison the map or leave
partially linked structures. Recovery preserves structural usability, not
lossless delivery or reclamation of every interrupted reservation. Ringbuf
submit/consume paths remain lock-free; queue/stack reads use their map mutex.
Perf buffers publish their mapping once and do not relocate after
initialization.

Helper writes and ring reservations try at most 16 times, perf producers 128.
A missed reservation returns null without changing host `errno`. Contended
control-plane SHM mutexes have a 100 ms deadline. This deadline does not
apply to attach contexts or lifecycle file locks. After a multithreaded
`fork()`, the child can inherit a lock whose owning thread no longer exists.

## Silent logging and `print` (`bpf_trace_printk`)

The runtime has no log sink. It only writes diagnostics and BPF trace
records into the shared log ring and exposes `bpftime_shm_log_ring_drain`
for syscall-server and CLI consumers. Producers never call output code,
open files, write to host streams or modify host `errno`. Before the ring
is bound, runtime messages are dropped. Output failures such as `ENOSPC`
remain silent and never fall back to host stdio or abort the process.

Set `BPFTIME_LOG_OUTPUT` in the syscall server to `console` or a file path.
Unset or empty keeps output silent. Console sends diagnostics and trace
text to stderr in the **server process**. Files support `~/` expansion
and rotate at 5 MiB with two backups. The writer locks each file generation
without waiting and retains the descriptor until rotation or failure.

The global segment contains a 64 KiB log ring. A producer reserves one
1 KiB record using the common ring layout and publishes up to 1008 payload
bytes. It drops on contention, missing storage or overflow. Logging uses
no file descriptors in the target. On server activity the original process
tries to drain up to 64 records. Concurrent calls skip a busy drain and logs
can wait until the next call or normal exit. On normal exit the server
flushes pending startup messages and drains until the ring is empty,
up to one ring capacity even if producers keep writing.

Console pipes and terminals use a private nonblocking descriptor per batch.
The server checks for a writable pipe before holding a read reference for
the batch so a reader disconnect cannot raise `SIGPIPE`. Sockets use
nonblocking sends with `MSG_NOSIGNAL`. Draining never changes host descriptor
flags or signal masks. A full or unavailable sink can lose the rest of a batch.
Named files and regular-file stderr receive each batch during activity.
Slow writes or rotation can delay the calling thread. Abrupt termination
can lose records still in the ring or in a pending batch.

Trace formatting reads at most 4096 format bytes and limits field widths and
precisions to 256. Integer arguments use 32 bits by default and 64 bits for
`l`, `ll` or `z`. A failed string probe produces an empty string.

`bpftime_shm_log_ring_drain(records, capacity)` copies up to `capacity`
records into the caller's `LogRecord` array and returns the count. Each
record has a signed `level` (negative for raw trace text) and `len` valid
bytes in `data`, without an implied terminator. Consumers can finish I/O
after the call returns. A null buffer, zero capacity or an unbound ring
returns zero. Quiesce producers before unmapping the global segment.

## Synthetic kernel reads

On Linux x86-64 and AArch64, BPF helper 35 returns an opaque address for
the current thread's 64 KiB task. Use probe reads for that address. Helper
158 and the native `bpftime_get_current_task` entry return the same storage
as a mapped pointer for direct loads. Both return zero on pool exhaustion.

The task's stack field points at a separate zero-filled 64 KiB window.
Registration resolves the field from kernel type information when available,
with byte 4096 as the fallback. The synthetic `x86_fsbase_write_task` and
`tls_set` symbols expose 128-byte instruction windows using the effective
thread-pointer offset. Reads may start inside a window. A binary read that
crosses its end returns `-EFAULT`. String reads stop at NUL or truncate to
the buffer size and clear the output on a source fault.

## `LD_PRELOAD` host-process redlines

- **Fork and reentrancy:** admit unrelated processes before initialization
  work; keep the fork child inert until `execve`. Use a static `initial-exec`
  TLS nesting/suppression guard so hook-to-libc recursion and signal reentry
  skip instrumentation without dynamic TLS allocation.
- **Host errors and progress:** never clobber host `errno`; return negative
  error codes internally. Only the outermost syscall-server POSIX boundary
  sets `errno`. No scattered save/restore wrappers; the recorded syscall-trace
  dispatch-edge restore is the explicit exception. Fail open on tracing
  failure; no aborts, unsolicited background threads, sleeps or polling waits.
  Hot paths issue no active syscalls beyond the exemptions in `DECISIONS.md`.
- **Descriptors and SHM lifetime:** use `O_CLOEXEC`/`SOCK_CLOEXEC`, close the
  SHM fd after `mmap`, and keep internal descriptors away from low host fd
  slots (especially 0–2). Bound `/dev/shm` consumption and reclaim only
  verified orphaned segments, never a live session. SHM is sized at creation
  by `BPFTIME_SHM_MEMORY_MB`; exhaustion returns `-ENOMEM` rather than growing
  a mapping behind other processes.
- **Exit and IPC:** quiesce callbacks before teardown; avoid `atexit` heap
  destructors racing active threads. IPC uses bounded timeouts and
  `MSG_NOSIGNAL`, so a disconnected peer cannot deliver `SIGPIPE` to the host.
- **Stack and ABI:** keep hot-path frames below roughly 1–2 KiB, with large
  scratch storage outside the stack. Preserve calling-convention registers,
  stack alignment and the x86-64 red zone in every trampoline. Preserve host
  signal dispositions; trap backends retain their explicit signal contract.

These are review requirements across the migration, not a claim that every
legacy path already satisfies them.

## Host memory access safety

Probe helpers select the event and sample context in `src/bpf_helper.cpp`.
`src/prog/helpers.rs` handles read-ahead and page-bounded strings. The
default Linux backend in `src/ffi.rs` uses raw
`process_vm_readv` / `process_vm_writev` and returns `-EFAULT` for bad addresses;
unchecked `memcpy` is an explicit benchmark-only build choice. A replacement
backend must preserve host signal handling and fault isolation, including
small-stack environments. Unverified probes must be treated as trusted code;
the verifier remains opt-in (`ENABLE_EBPF_VERIFIER`).

The event-scoped read-ahead window uses at most 512 bytes of static TLS
(`BPFTIME_PROBE_READ_WINDOW_BYTES`, default 512; lookbehind defaults to 64).
It serves one event's coherent source snapshot. Cache-hit destinations are
checked for null and otherwise trusted as writable BPF buffers. With
verification disabled, invalid non-null destinations can still fault the host
(#838). Disabling the window retains exact reads for every event.

## Build and validation

CMake integrates the Rust static library and generated header. From the
repository root, `make build` builds the project and `make unit-test-runtime`
runs Rust tests in `runtime/src/tests/` and native integration tests in `syscall-server/test/`.
Attach and tail-call suites live under `attach/`. Fuzz harnesses live in `tools/fuzz/`.
Prefer upstream kernel BPF selftests for general BPF semantics, and focused
local tests for SHM layout, dead-owner recovery, fork behavior and host safety.
See [`usage.md`](../usage.md) for configuration and
[`attach/README.md`](../attach/README.md) for attachment/layering contracts.
