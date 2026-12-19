# `runtime/` guidance

Core userspace eBPF runtime: the shared-memory object registry, BPF maps and
ringbufs, syscall emulation (`syscall-server/`), and the injected agent
(`agent/`). Read the root `AGENTS.md` first; its `LD_PRELOAD` Production
Safety Redlines and Host-process safety invariants are binding here.

- **Runtime five redlines (`DECISIONS.md` 2026-12-18)**:
  - Zero C++ exceptions (`#1281`): `runtime/` and `attach/` must never use `throw`, `<stdexcept>`, or `try/catch` for error handling — return explicit negative `errno` / status values, replace bare `std::get` with `std::get_if`, and target `-fno-exceptions`. Temporary narrow `catch (...)` guards are allowed solely around legacy Boost allocation calls (zero allocations or throwing logs inside `catch`) until `boost::interprocess` is removed.
  - Zero heap `std::` containers & zero runtime alloc/free (`#1280`) with compiler-enforced `-fno-exceptions` rollout (`#1315`): preallocate flat fixed storage mapped once at setup/map creation; forbid `std::` container data structures (`std::unordered_map`, `std::map`, `std::set`, `std::list`, `std::deque`, `std::vector`, heap `std::string`, `std::shared_ptr`, and `static` heap containers with `__cxa_atexit`) in `runtime/`; actively replace `boost::interprocess` dynamic containers and `managed_shared_memory` ASAP. Non-allocating, trivially destructible `std::` value/view primitives (`std::array`, `std::span`, `std::string_view`, lock-free `std::atomic`, trivial `std::optional`/`std::variant`, `<charconv>`) are allowed and preferred over raw C arrays and raw `(ptr, len)` pointer pairs; use explicit bounds checks with `[]`, `has_value()`/`*opt`, and `std::get_if` rather than `.at()`, `.value()`, or throwing `std::get`, with `-fno-exceptions` to be enforced in CMake under #1315.
  - Minimal concurrency & zero lock poisoning (`#1282`, `#1289`): prefer process/thread-local flat storage and lock-free atomics; never add ad-hoc `std::mutex` in `runtime/`; only minimal unavoidable cross-process writes may use short, bounded non-blocking self-healing `robust_shm_recovering_mutex`; keep `runtime/` code as small as possible.
  - Zero internal `errno` mutation, zero host `errno` save/restore wrappers, & **no unapproved active syscalls** (`write`, `read`, `socket`, `connect`, `sendmsg`, `recvmsg`, `open`, `mmap`, `eventfd`, etc.; only explicit exemptions in `DECISIONS.md` apply): `runtime/` and `attach/` must not write `errno = ...` (return negative error codes or explicit out-parameters instead) and must not add or keep `saved_errno` / `errno_guard` / `host_errno_guard` save/restore wrappers; set `errno = -rc` solely at the outermost `runtime/syscall-server/` POSIX syscall emulation boundary. `runtime/include/robust_shm_mutex.hpp` stays under its explicit-approval gate unless separately approved.
  - All BPF print goes through the shared-memory trace pipe ring buffer (hard redline, `DECISIONS.md` 2026-12-18, #253): every print helper — `bpf_trace_printk`, `bpf_trace_vprintk`, and the GPU helper `puts` forwarding path — formats on the caller stack and publishes into the lock-free preallocated `bpftime_trace_pipe`; never print/printf/puts/fwrite/`SPDLOG_INFO` to host `stdout`/`stderr`, not even as a fallback when no reader is attached (drop silently when the ring is unavailable). No FIFO, no `open()`/`write()`/`stat()`/SIGPIPE handling, no heap buffer, no lock on this path.
- Prefer preallocated fixed-size lock-free atomics (L0). Per-CPU maps
  (`PERCPU_ARRAY`, `PERCPU_HASH`), fixed-slot/atomic maps (`ARRAY`,
  `PROG_ARRAY`, `PERF_EVENT_ARRAY`, `BLOOM_FILTER`, `RINGBUF`), `HASH` and
  `LRU_HASH` must never take a global `bpf_map_handler::map_lock`
  (`should_lock = false`; `HASH`, `LRU_HASH` and `PERCPU_HASH` share the
  preallocated `bpftime_hash_map` with lock-free `lookup` and sharded write
  stripes). `LPM_TRIE` also keeps
  `should_lock = false`: a preallocated node pool with lock-free `lookup` and
  one recover-and-continue write lock. `HASH_OF_MAPS` stores its 4-byte inner
  map ids in `bpftime_hash_map` and also keeps `should_lock = false`. All host
  cross-process shared-memory lock primitives, RAII guards, and
  blocking-vs-`trylock` dispatch live
  **exclusively** in `runtime/include/robust_shm_mutex.hpp`
  (`bpftime::robust_shm_mutex`, `PTHREAD_PROCESS_SHARED | PTHREAD_MUTEX_ROBUST`;
  GPU/PTX device-side spinlocks in `attach/nv_attach_impl/trampoline/` are out
  of scope): forbid defining or calling raw host `pthread_mutex_*`,
  `pthread_spinlock_t`, `boost::interprocess::interprocess_*mutex`, custom
  spinlocks, or bespoke lock wrappers outside
  `runtime/include/robust_shm_mutex.hpp`, and never nest
  private inner locks inside legacy container maps (`QUEUE`, `STACK`,
  `STACK_TRACE`, where `should_lock = true` delegates locking solely to
  `bpf_map_handler::map_lock` via `with_robust_shm_lock`). Adding any new
  lock, new lock callsite, or lock
  policy change outside the approved L0–L3 inventory in `DECISIONS.md` requires
  an explicit recorded reason and prior maintainer approval. Lock poisoning
  (taint / latch-on-death) is forbidden: new code must never introduce or move
  structures onto a poison-on-death `robust_shm_mutex(false)` lock; design
  shared-memory structures to be preallocated and crash-safe with lock-free
  atomics or self-healing `robust_shm_recovering_mutex`.
- Every internal fd (shared memory, eventfd, sockets) is `O_CLOEXEC`/
  `SOCK_CLOEXEC`, and process-local locks stay safe after a multi-threaded
  `fork()`.
- Fail open: unavailable shared memory, a full ringbuf, or an
  `ENOTRECOVERABLE` mutex skips tracing without blocking, aborting, or
  changing the host exit status. Every BPF helper registered into
  `bpftime_helper_info` or `ebpf_helper_register_callback` must be `noexcept`
  (enforced at compile time by `bpftime::bpftime_helper_fn` and `-Werror=terminate`
  / `-Werror=exceptions`; raw `void *` casts are deleted), replace execution-path
  `throw` with error returns, and catch SHM `bad_alloc` only at actual allocation
  boundaries before returning across uBPF/LLVM JIT frames.
- Shared-memory objects are allocated via `bpftime::shm_construct` /
  `bpftime::shm_find_or_construct` (`runtime/include/bpftime_shm_safe.hpp`),
  enforcing `shm_safe_type<T>` (no `virtual` functions/`vptr`, raw/member
  pointers, C++ references, or process-local STL heap containers/`std::mutex`)
  and `shm_init_ctx` (never store `managed_shared_memory &` in SHM). Plain
  `int` OS file descriptors are likewise forbidden in SHM by review rule; keep
  per-process fds, `mmap` pointers, and CUDA handles in `.bss` tables.
- Init and IPC paths never sleep/poll or take unbounded `flock(LOCK_EX)` or
  untimed socket waits (`SO_SNDTIMEO`/`SO_RCVTIMEO` + `MSG_NOSIGNAL` required):
  use non-blocking acquisition and leave startup ordering to the CLI.
