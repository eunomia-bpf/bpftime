# `runtime/` guidance

Core userspace eBPF runtime: the shared-memory object registry, BPF maps and
ringbufs, syscall emulation (`syscall-server/`), and the injected agent
(`agent/`). Read the root `AGENTS.md` first; its `LD_PRELOAD` Production
Safety Redlines and Host-process safety invariants are binding here.

- Hot paths (uprobe/syscall callbacks, BPF helpers, ringbuf/map operations,
  constructor early-exit and detach) obey the "Four Zeros": no libc heap
  allocation or deallocation (no `std::unordered_map`, `std::map`, growing
  `std::vector`, heap `std::string`, `std::shared_ptr`, or `static` heap-owning
  C++ containers with `__cxa_atexit` destructors in injected code — only
  zero-alloc trivially destructible tools like `std::atomic`, `std::array`,
  `std::span`, `std::string_view`, POD `std::optional`), no dynamic Boost
  `segment_manager` shared-memory allocation (preallocate flat fixed layouts
  once at setup and eliminate `boost::interprocess` dynamic containers, #1280),
  no non-robust cross-process locks or ad-hoc `std::mutex` in injected code,
  and **no unapproved active syscalls** (`write`, `read`, `socket`, `connect`,
  `sendmsg`, `recvmsg`, `open`, `mmap`, `eventfd`, etc.; preserve host `errno`
  — only explicit exemptions in `DECISIONS.md` apply).
- **Zero C++ exceptions (`#1281`)**: `runtime/` and `attach/` must never use
  `throw`, `<stdexcept>`, or `try/catch` for error handling — return explicit
  negative `errno` / status values and use `std::get_if` instead of bare
  `std::get`. Keep narrow `catch (...)` guards only at third-party Boost/STL
  allocation boundaries (with zero allocations or throwing logs inside `catch`)
  until Boost dynamic allocation is removed, targeting `-fno-exceptions`.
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
  private inner locks inside L2 container maps (`QUEUE`, `STACK`,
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
