# bpftime runtime design

The runtime shares BPF objects between processes and executes programs inside
a host that must keep running even when tracing fails. The key design question
is **who needs to see these bytes, and for how long?**

| Lifetime | Storage | Examples |
| --- | --- | --- |
| Shared session | Fixed shared memory (SHM), addressed by offset or index | Handler slots, map payloads, published task offsets, log records |
| Loaded process | Private zero-initialized storage (`.bss`) | Local mapping base, process identity, ownership generation |
| Thread or event | Compact thread state, scoped to its owner | Execution context, sample, probe snapshot, recursion guard |
| One probe read | Synthesize the requested bytes | Task fields and instruction windows |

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
- Require `#![forbid(unsafe_code)]` throughout `shm/`, `map/`, `handler/`
  and `prog/`. Confine unavoidable `unsafe` to the smallest OS and memory
  operations in `sys/` and foreign calls in `ffi.rs`. Count unsafe functions,
  blocks, implementations and raw pointers across the whole change. Replacing
  `unsafe fn` with `fn { unsafe { ... } }` alone removes no safety obligation.

[The crate root](src/lib.rs) denies unchecked `unwrap` and `expect` use.
The runtime calls the VM. The VM’s [shared panic handler](../vm/vm-core/src/lib.rs)
references the deliberately undefined `__bpftime_nostd_panic_forbidden`
so a reachable panic fails the final no-std link. Review foreign calls
separately for allocation and abort paths.

## Unidirectional module architecture

Read left to right from foundation to consumer. Imports point back toward
the foundation. The two middle consumers share the map layer.

```text
sys/ -> shm/ -> map/ -> {handler/, prog/} -> attach/ -> ffi.rs
```

| Under `src/` | Responsibility |
| --- | --- |
| [sys/](src/sys/) | OS calls, mapping and atomic access, pthread primitives, CPU and thread access |
| [shm/](src/shm/) | Session lifetime, segment layout, allocation, slot publication, ring geometry and lock policy |
| [map/](src/map/) | Validate map attributes, choose storage, implement each family's operations |
| [handler/](src/handler/) | Resolve descriptors to live objects, manage their backing storage and route operations |
| [prog/](src/prog/) | Audit instructions and map references, implement helper algorithms and coordinate execution and tail calls |
| [attach.rs](src/attach.rs) and [attach/](src/attach/) | Publish backend registrations, manage local context ownership and connect events to programs |
| [ffi.rs](src/ffi.rs) | Validate foreign inputs, translate results and expose the minimal public C ABI |

Rust callers use Rust functions directly. Keep `export!` and `#[no_mangle]`
at the C boundary, only for real native consumers such as C/C++ examples
and benchmarks. See [the public SHM header](include/bpftime_shm.h).
A lower layer must never import `crate::ffi::*` or individual definitions
from `ffi`. Put shared types with the layer that owns their invariants.
Device-specific registration belongs in the [external backends](../attach/README.md).
Keep GPU/CUDA hooks, map IDs and symbol conventions out of the generic core.

**Baseline.** The diagram is the required direction. For example,
[segment.rs](src/shm/segment.rs) still imports `crate::ffi::*` and uses raw
pointers. `ffi.rs` includes files from `handler/` and `attach/` that still
contain native entry points. `arm_cuda`, `GPU_HASH` and the `cuda__` prefix
are remaining backend dependencies. Some modules enforce the unsafe ban
only on individual functions. Remove these exceptions as their owners change.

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
pointer arithmetic in `shm/`. The existing [`sys::View`](src/sys/mod.rs)
still requires its caller to prove layout and lifetime.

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
separate from lifecycle file locks and process-local attach synchronization.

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
  An explicit `u8` budget is always below 256. Zero means one attempt.
  One-shot callers may use `take()` directly. Perf producers use 128 tries.
- `acquire_stripe` stops after one batch of 16 misses if the bucket
  generation is unchanged. Progress permits up to 16 batches of 16.
  Each batch has a `u8` budget. The full operation can reach 256 tries.
- Exhaustion increments `SHM_TRYLOCK_SKIPS` for the bounded acquisition.
  `acquire()` and `acquire_stripe` return `-EBUSY`. Optional callers can
  skip or return null. No clock, deadline, blocking `pthread_mutex_lock`
  or `pthread_mutex_timedlock` belongs on this path.

## Process and per-thread state

### Why use `.bss` instead of `.tbss`?

A private `.bss` object is zero-initialized once per loaded image. Each
thread needs its own copy of `.tbss`. With `initial-exec` TLS, a library
loaded by `dlopen` needs space in the existing static TLS block. The
[glibc surplus calculation](https://github.com/bminor/glibc/blob/master/elf/dl-tls.c)
includes a 512-byte optional allowance in a historical default total of
1,664 bytes (about 1.6 KiB). Other libraries, alignment and loader settings
affect what remains. No library can count on that much free space.

**Baseline.** [sys/helpers.rs](src/sys/helpers.rs) puts `PerThread` in TLS.
[#1777](https://github.com/eunomia-bpf/bpftime/pull/1777) measured 784 bytes
for `bpftime_tls`, including a 512-byte probe buffer inside `HelperTls`.
Growing this record can make host `dlopen` fail. Duplicating TLS access
assembly across five OS/architecture combinations also grows the unsafe
surface (Linux x86-64, AArch64 and RISC-V, Darwin x86-64 and AArch64).

**Design.** Give mutable state one flat, process-private home in `.bss`.
Keep process identity (`pid`, `comm`, `cgroup`, `uid_gid`) and fork
generation (`fork_gen`) together. Preserve the distinction between local
and host IDs. Keep `tid`, execution state, callback context and event scratch
private to the owning thread. A sample supplies its own identity and thread
pointer for the duration of replay. Never share a mutable event snapshot
between threads or treat changing credentials as immutable.

Use one `after_fork()` reset in the surviving thread to invalidate inherited
identity, thread ownership and stale leases. Do not allocate a new mapping,
maintain lazy bitmaps or add per-file caches. Keep `.tbss` empty except for
a minimal static nesting/suppression guard where recursion or signal entry
requires it. The current [fork callback](src/ffi.rs) still dispatches
separate resets to ownership, task and identity code.

### Synthetic kernel reads

On Linux x86-64 and AArch64, `bpf_get_current_task` (35) and
`bpf_get_current_task_btf` (158) share `current_task()`. The syscall server
[resolves offsets from kernel BTF](../syscall-server/src/btf.rs) when
available and [publishes them together](../syscall-server/src/context.rs)
in `task_offsets`. The fallback stack field is at byte 4096. Use
`bpf_probe_read_kernel` to read fields.

**Baseline.** [sys/task.rs](src/sys/task.rs) still reserves 32 `TaskSlot`
entries. Each contains a 64 KiB task image and a 64 KiB stack. Both helpers
return a mapped image while the thread holds a slot and zero if no slot is
available. The limit applies to task reads, independently of callback admission.

**Design in [#1806](https://github.com/eunomia-bpf/bpftime/pull/1806).**
Delete the 4 MiB `POOL`, `USED` bitmap, thread index, `pthread_key_create` call and exit
destructor. Return one opaque task address. Inside `probe()`, start with
zero bytes and overlay only the parts of four fields intersecting the read.

| Field | Value at read time |
| --- | --- |
| `stack` | Address of one shared, read-only, zero-filled 64 KiB `ZERO_STACK` |
| `tp` / `fsbase` | Current thread pointer or the sample's saved base |
| `pid` | Thread ID, low 32 bits of `identity()` |
| `tgid` | Process ID, high 32 bits of `identity()` |

A saved task address resolves against the **reader's** thread or sample.
Never use it for identity or dereference it directly. A direct load can fault.
The zero stack itself remains readable. It has process lifetime and needs no
per-thread storage. The read-only static occupies `.rodata` in the measured
build, leaving no task pool in `.bss`.

This removes the task-slot ceiling without a replacement allocator. #1806
reported 4,096 of 4,096 concurrent readers succeeding, up from 32. Larger
counts need no additional task slots. Static task storage falls from 4 MiB
to 64 KiB (98.4% less). This is a storage comparison. Repeated warm reads
pay for synthesis each time.

The synthetic `x86_fsbase_write_task` and `tls_set` instruction windows each
span 128 bytes. [`tp_stub`](src/prog/helpers.rs) encodes the effective
thread-pointer offset when representable. Binary reads may start inside
a window. Crossing its end returns `-EFAULT`.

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
`DEFAULT_LOGGER_OUTPUT_PATH` value compiled into the server is used; it is
empty (silent) unless set at build time. Abrupt exit can lose pending records.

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

[ffi.rs](src/ffi.rs) selects synthetic, local, captured stack or remote sample
memory. For checked Linux transfers, [sys/helpers.rs](src/sys/helpers.rs)
uses raw `process_vm_readv` / `process_vm_writev`. A short transfer of the
requested bytes or a bad address returns `-EFAULT` without changing host
signal handling. `probe_write_user` rejects sample replay and invalidates
the local read window before a write. Unchecked copies are for benchmarks only.

[prog/helpers.rs](src/prog/helpers.rs) limits read-ahead to the current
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
| Scattered identity and oversized TLS | Follow `pid`, `tid`, `comm`, `cgroup` and fork generation through `ffi.rs`, `prog/helpers.rs`, `sys/helpers.rs`, `attach/owner.rs` and `sys/task.rs`. Consolidate in `.bss` with one reset. Avoid another 784-byte TLS record or five assembly variants. |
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
