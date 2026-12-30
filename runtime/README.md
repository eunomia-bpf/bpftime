# bpftime runtime design

The runtime shares BPF objects between processes and executes programs inside
a host that must keep running even when tracing fails. The key design question
is **who needs to see these bytes, and for how long?**

| Lifetime | Storage | Examples |
| --- | --- | --- |
| Shared session | Fixed shared memory (SHM), addressed by offset or index | Handler slots, map payloads, log records |
| Loaded process | Private zero-initialized storage (`.bss`) | Local mapping base, process identity, ownership generation |
| Thread or event | Compact thread state, scoped to its owner | Execution context, sample, probe snapshot, recursion guard |
| One probe read | Read the calling thread’s task directly | Task fields and the zero stack |

This document defines the design contract. **Baseline** notes identify gaps
in `46a59f5` so callers can distinguish current behavior from migration targets.

## Purpose and core principles

- Keep the core pure `#![no_std]` Rust, with zero C++ implementation and no
  `alloc` or foreign heap allocation. Reserve flat storage at setup or map
  creation. A callback must never panic, abort, change host `errno` or issue
  an unapproved active syscall. Propagate negative errors or the documented
  failure sentinel. Skip tracing if it cannot proceed safely.
- **Never add a mechanism to improve a metric.** First delete the work or
  state that creates the cost. Do not trade a smaller resident set or fewer
  function annotations for extra pools, bitmaps, caches, shims or state machines.
- Inherit `unsafe_code = "deny"` and `unsafe_op_in_unsafe_fn = "deny"` from
  the workspace. Limit exceptions to foreign calls, OS interfaces and raw
  memory access. Use explicit blocks even in unsafe functions. Count unsafe functions,
  blocks, implementations and raw pointers across the whole change. Replacing
  `unsafe fn` with `fn { unsafe { ... } }` alone removes no safety obligation.

[The crate root](src/lib.rs) denies unchecked `unwrap` and `expect` use.
The runtime calls the VM. The VM’s [shared panic handler](../vm/vm-core/src/lib.rs)
references the deliberately undefined `__bpftime_nostd_panic_forbidden`
so a reachable panic fails the final no-std link. Review foreign calls
separately for allocation and abort paths.

## Unidirectional module architecture

Read left to right from foundation to consumer. Imports point back toward
the foundation.

```text
sys/ -> shm/ -> map/ -> {handler/, helper/} -> prog/ -> attach/ -> ffi.rs
```

| Under `src/` | Responsibility |
| --- | --- |
| [sys/](src/sys/) | OS calls, mapping and atomic access, pthread primitives, CPU and thread access |
| [shm/](src/shm/) | Session lifetime, allocation, slot publication, concurrent storage and lock policy |
| [map/](src/map/) | Validate BPF attributes and flags, translate keys, CPU slots, descriptors and record formats |
| [handler/](src/handler/) | Create and retire objects, bind backends and route descriptor operations |
| [helper/](src/helper/) | Implement BPF helpers, VM register adapters and sequence output. Both ufunc IDs retain their return values for an empty registry. |
| [prog/](src/prog/) | Audit instructions and map references, load programs and coordinate execution. Live callbacks and sample replay both allow up to 128 userspace tail calls. |
| [attach.rs](src/attach.rs) and [attach/](src/attach/) | Publish backend registrations, manage local context ownership and connect events to programs |
| [ffi.rs](src/ffi.rs) | Validate foreign inputs, translate results and expose the minimal public C ABI |

Rust callers use Rust functions directly. Keep `export!` and `#[no_mangle]`
at the C boundary, only for real native consumers such as C/C++ examples
and benchmarks. See [the public SHM header](include/bpftime_shm.h).
A lower layer must never import `crate::ffi::*` or individual definitions
from `ffi`. Put shared types with the layer that owns their invariants.
Device-specific registration belongs in the [external backends](../attach/README.md).
Keep GPU/CUDA hooks, map IDs and symbol conventions out of the generic core.

**Current boundary.** [ffi.rs](src/ffi.rs) owns native entry points. Execution lives in
[prog/vm.rs](src/prog/vm.rs), with map dispatch and link ownership in
[handler/storage.rs](src/handler/storage.rs) and [attach/owner.rs](src/attach/owner.rs).
One attachment context owns backend registrations and merged dispatch.
The software sampler uses the program table directly, without creating a context.

The first static `MapBackend` installed in the device slot owns device state
through teardown. The NVIDIA backend registers at load time and accepts
repeated registration of that same backend. Static map-only consumers link with
`-u bpftime_nv_init` to pull the initializer from the archive before map
creation. Device, kernel-shared, and external maps share `MapBackend` element
dispatch and keep their own slab lifetime. CPU-only builds reject device map
creation with `-EOPNOTSUPP`.

## Shared memory and lock policy

### Create once, publish once

1. The exclusive creator sizes the POSIX segment from `BPFTIME_SHM_MEMORY_MB`.
   [sys/shm.rs](src/sys/shm.rs) owns the segment's single `mmap` boundary.
   On Linux open with `O_CLOEXEC`. Check the actual file size before mapping
   to avoid `SIGBUS` on a visible but unsized object. `map` consumes the fd,
   closing it immediately after the attempt, including on failure.
2. [shm/segment.rs](src/shm/segment.rs) initializes the header, slot layout
   and free space, then publishes `MAGIC` with release ordering. Openers use
   acquire ordering and check the layout tag, length, page size and table
   bounds. Reject incomplete or incompatible segments. A layout change
   requires matching builds and a fresh segment.
3. Allocate aligned spans inside that fixed region. Report storage exhaustion
   as `-ENOMEM`. Never grow, truncate or remap storage behind live peers.
   Build a record before publishing its index or state. Quiesce readers
   before reuse or unmapping. Reclaim only verified orphans in `/dev/shm`.

Only offsets and indices travel between processes. Keep OS descriptors,
mapping addresses and driver handles local. The interface above `sys/shm.rs`
must expose bounded views and atomics. Validate alignment, offset and length
against the live mapping without overflow before projecting a field. Never
hand out a mutable slice over concurrently shared bytes or perform raw
pointer arithmetic in `shm/`. A live descriptor resolves through
[`Mapped::handler`](src/shm/handler_manager.rs) and [`Mapped::slab`](src/shm/segment.rs).
The slab view keeps the allocation pointer and length for the trailing locks
and payload. Keep the descriptor live or retain the allocation through use.

### L0 first, L1 only where writers need exclusion

| Operation | L0 — lock-free | L1 — bounded SHM mutex |
| --- | --- | --- |
| `ARRAY`, `PERCPU_ARRAY`, `PROG_ARRAY`, `PERF_EVENT_ARRAY`, `ARRAY_OF_MAPS` | Fixed slots | None for table access |
| `HASH`, `LRU_HASH`, `PERCPU_HASH`, `LRU_PERCPU_HASH`, `HASH_OF_MAPS` | Lookup | Writes use 64 stripes |
| `LPM_TRIE` | Lookup over preallocated nodes | One writer lock |
| `RINGBUF`, `STACK_TRACE`, `BLOOM_FILTER` | Atomic claims and publication, fixed slots or bits | None for map operations |
| `QUEUE`, `STACK` | — | Reads and mutations share the map's lock |

Per-CPU scratch may require a vCPU lease across execution and nested tail
calls. Perf output has its own writer lock, distinct from array access.
Segment allocation and release share the header lock. Keep these cases
separate from process-local attach synchronization.

**Every SHM mutex acquisition uses `pthread_mutex_trylock`** since
[#1798](https://github.com/eunomia-bpf/bpftime/pull/1798).
[sys/lock.rs](src/sys/lock.rs) owns pthread storage and one attempt.
Set `PTHREAD_PROCESS_SHARED` and, on Linux, `PTHREAD_MUTEX_ROBUST`.
Darwin provides process sharing only. On Linux `EOWNERDEAD` transfers
ownership. Call `pthread_mutex_consistent` before continuing. If recovery
fails, release the guard and skip the operation. Never poison the map.
Publication order must preserve structural integrity even if a writer dies.
An interrupted record or a missed deallocation can still be lost.

[shm/lock.rs](src/shm/lock.rs) owns the bounded retry policy.

- `acquire()` defaults to **16 total attempts**, including the first try.
  Explicit `u32` budgets clamp to `1..=65,536` (`MAX_TRYLOCK_ATTEMPTS`).
  Syscall-origin map mutations (`acquire_for_call(true)`) and segment control
  paths use `65,536` attempts; probe-helper mutations keep `16`. One-shot
  callers may use `take()` directly. Perf producers use 128 tries.
- `acquire_stripe` selects `16` attempts for probe helpers and `65,536` for
  syscall-origin callers, capping outer batches at
  `min(65,536 / attempts, 16)` so total tries never exceed `65,536`. A
  changing stripe may run up to 16 batches of 16 (`256` tries) on helper paths
  or one batch of `65,536` on syscall paths, with `attempt * 3` spin hints for
  the first 16 attempts and one `spin_loop()` hint thereafter.
- Exhaustion increments `SHM_TRYLOCK_SKIPS` for the bounded acquisition.
  `acquire()`, `acquire_for_call()`, and `acquire_stripe()` return `-EBUSY`.
  Optional callers can skip or return null. No clock, deadline, blocking
  `pthread_mutex_lock` or `pthread_mutex_timedlock` belongs on this path.

## Process and per-thread state

[Process and thread storage](src/sys/task.rs) lives in private `.bss`.
`PROCESS` holds local and host PIDs, executable name, PID namespace, cgroup
and fork generation. Its `uid_gid()` reads live credentials because they can
change between events. `THREADS[16384]` holds each thread’s TIDs, task,
callbacks, execution state, sample and scratch. The active callback lends
its 512-byte probe window to nested calls.

On Linux x86-64 the table reserves 5,898,240 bytes (5.6 MiB, 360 bytes per
slot) in demand-paged `.bss`. It adds zero data bytes to the binary.
Untouched pages contribute zero RSS. Slots share pages, so a page can
remain resident after a thread exits.

The 8-byte initial-exec `bpftime_guard` in `.tbss` skips reentry during
assignment. Only the first claim probes the table from a hash of the guard
address. Subsequent `tls()` calls load the slot pointer from the guard in
O(1). On Linux a claim can reuse a slot once `tgkill` reports the owner
gone and the generation and TID still match. At live capacity new threads
skip tracing. The [concurrency test](src/tests/helpers/probe.rs) fills the
table before 4,096 workers reclaim slots.

The [fork handler](src/attach/owner.rs) resets identity and releases other
threads’ slots while preserving the survivor’s callback scope and leases.
On Linux an active preload child keeps probes and joins the shared session
only when `/proc/self/task` confirmed one thread before the fork. Otherwise
the child drops the mapping and stays inert until `execve`.

### Userspace BTF

The syscall server serves [built-in BTF](src/btf.rs) at `/sys/kernel/btf/vmlinux`
(1,639 bytes on x86-64, including `pt_regs` and both `trace_event_raw_sys_*`
and `syscall_trace_*` syscall contexts). `BPFTIME_RUN_WITH_KERNEL=1`
or `true` keeps the host file. `BPFTIME_BTF_PATH` takes precedence over both.
Task iterator overrides must match the [104-byte C layout](./src/btf.rs) and
`bpf_iter_task` type ID 20. Rebuild native clients and start a fresh shared
session when upgrading from the layout with published task offsets.

With host BTF or a path override, helpers 35 and 158 return zero because
external CO-RE offsets can exceed the 104-byte task. With built-in BTF on
Linux x86-64 and AArch64, they return the calling slot’s `TaskStruct`.
Direct loads and helper 113 see the same thread or replay
sample, including the thread pointer. The stack points to a shared read-only
64 KiB `ZERO_STACK`, aligned to 64 KiB for page-aligned stack discovery on
4 KiB, 16 KiB and 64 KiB hosts. [Instruction windows](src/helper/mod.rs) encode the
fixed thread-pointer offsets. Task iterators fill the same layout from procfs.
Replayed perf samples also expose cached procfs `flags` and a read-only
slot-local `task.signal` (`signal_struct` with `nr_threads` at offset 4, null
when absent); local and async callbacks keep zero flags with no procfs reads.

### Asynchronous logging

Diagnostics and `bpf_trace_printk` publish to the [shared log ring](src/logger.rs).
Its 64 KiB data area holds 1 KiB records with up to 1,008 payload bytes each.
Producers drop messages on contention, overflow or missing storage. They
never open a sink, print to host streams or fall back to synchronous output.

`drain_logs(&mut [LogRecord])` returns the number copied, zero for an empty
slice or unbound ring. Read `len` bytes of `data` without assuming a trailing
NUL. A negative `level` denotes raw trace text. The
[server](../syscall-server/src/log_output.rs) handles output after draining.
`BPFTIME_LOG_OUTPUT` selects `console` or a path. When unset or empty, the
`DEFAULT_LOGGER_OUTPUT_PATH` value compiled into the server is used; when that
is empty too, the syscall server prints warnings and errors to `stderr` while
info, debug and raw trace text stay silent. Abrupt exit can lose pending records.

## Host safety under `LD_PRELOAD`

- Check process admission before initialization. Bypass recursive and signal
  reentry. After a multithreaded fork, leave the child inert until `execve`.
  Never wait on a lock that a vanished thread may own.
- Preserve host `errno`. Only the outermost syscall-server POSIX emulation
  boundary translates negative status into `errno`. Avoid save/restore
  wrappers. The single syscall-trace dispatch exception and allowed active
  syscalls are recorded in [DECISIONS.md](../DECISIONS.md).
- Use `O_CLOEXEC` or `SOCK_CLOEXEC` and avoid low host descriptors, especially
  0–2. Bound IPC waits and use `MSG_NOSIGNAL` on sockets. No unsolicited
  threads, sleeps or polling waits. Quiesce callbacks before teardown.
  Do not rely on heap destructors at exit.
- Keep hot-path stack frames below roughly 1–2 KiB. Preserve registers,
  stack alignment, the x86-64 red zone, signal masks and dispositions.
  Respect each trap backend's signal forwarding contract.

### Probe memory safety

[helper/adapters.rs](src/helper/adapters.rs) selects synthetic, local, captured stack or remote sample
memory. For checked Linux transfers, [sys/os.rs](src/sys/os.rs)
uses raw `process_vm_readv` / `process_vm_writev`. A short transfer of the
requested bytes or a bad address returns `-EFAULT` without changing host
signal handling. `probe_write_user` rejects sample replay and invalidates
the local read window before a write. Writes overlapping `THREADS` or
`PROCESS` return `-EFAULT` even with unchecked benchmark copies.

[helper/mod.rs](src/helper/mod.rs) limits read-ahead to the current
outer callback generation, including nested tail calls. The window defaults
to 512 bytes (also the maximum), with 64 bytes of lookbehind. Set
`BPFTIME_PROBE_READ_WINDOW_BYTES` to zero for exact reads. Speculation
stays within one 4 KiB page. Oversized or straddling requests use an exact
transfer. String reads check for NUL before crossing each page and clear
the output on source faults.

A cache hit copies directly to a BPF stack or map buffer. Null and range
checks cannot prove that an arbitrary non-null destination is writable.
Unverified programs must be trusted ([#838](https://github.com/eunomia-bpf/bpftime/issues/838)).

## Historical design drift and regression checks

| Drift | What to check in a change |
| --- | --- |
| Lock waits | #1798 superseded the 100 ms `pthread_mutex_timedlock` fallback. Reject blocking locks. Check the 16-try default, `u8` batch bound and `EOWNERDEAD` recovery. |
| Capacity by adding machinery | [#1788](https://github.com/eunomia-bpf/bpftime/pull/1788) proposed `MAP_NORESERVE`, a 64-word bitmap, dirty-offset tracking and signal/fork fences. Delete the pool as in #1806 and keep one `ZERO_STACK`. |
| Scattered identity and oversized TLS | Keep mutable task state in `THREADS`, process identity in `PROCESS` and only the reentry guard in runtime TLS. |
| Reversed dependencies | Reject upward `use crate::ffi::*` and Rust-only `export!` or `#[no_mangle]` entries in `handler/` or `attach/`. Keep the public C surface in `ffi.rs`. |
| Cosmetic safety changes | Replace raw SHM arithmetic with bounded views from `sys/`. Compare total `unsafe` use and raw pointers before and after, including code moved between files. |

## Build and validation

From the repository root, build release artifacts before native integration.
The offline tests need the workspace dependencies available locally.

```sh
make release
cargo test --locked --offline -p bpftime_runtime
bash syscall-server/test/runtime.sh
```

For runtime changes, exercise the affected boundary, including contention
and owner death for locks, concurrent readers and fork for identity, or
partial and invalid reads for probes. See [usage](../usage.md) for settings,
[attachment contracts](../attach/README.md) for backend integration and
[the decision record](../DECISIONS.md) for rationale and superseded rules.
