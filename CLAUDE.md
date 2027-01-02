# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

bpftime is a high-performance userspace eBPF runtime and general extension framework. It enables running eBPF programs in userspace for observability, networking, GPU, and other use cases, achieving up to 10x better performance than kernel eBPF for certain operations.

## Common Development Commands

### Build Commands

```bash
# Build the default workspace members in debug or release mode
make build
make release

# Build with server-side LLVM AOT compilation
make release FEATURES=llvm-aot

# Build just the runtime
make -C runtime build

# Clean build artifacts
make clean
```

### Testing Commands

```bash
# Run workspace tests
make test

# Run runtime tests only
make -C runtime test

# Run the Linux process admission test
cargo test --locked --offline -p bpftime_agent --test process_filter -- --test-threads=1
```

### Running Examples

```bash
# Build example programs
make -C example/malloc

# Load and run eBPF program
export PATH=$PATH:~/.bpftime/
bpftime load ./example/malloc/malloc
bpftime start ./example/malloc/victim

# Attach to running process (requires sudo)
sudo bpftime attach <pid>
```

### Development Tools

```bash
# Install release binaries and libraries into ~/.bpftime
make install
```

## Architecture & Code Structure

### Component Organization

The codebase is organized into distinct components that interact through well-defined interfaces:

1. **`vm/`** - Virtual Machine implementations
   - `vm-core/`: Core VM interface and abstractions
   - `llvm-jit/`: LLVM-based JIT/AOT compiler (high performance)
   - Supports multiple backends (LLVM JIT, ubpf)

2. **`runtime/`** - Core runtime functionality
   - `include/`: Public APIs and interfaces
   - `src/handler/`: Handler pattern for managing eBPF objects (programs, maps, links)
   - `src/bpf_map/`: Map implementations (hash, array, ringbuf, etc.)

3. **`syscall-server/`** - Top-level fake kernel (`bpftime-syscall-server`)
   - Intercepts eBPF syscalls for compatibility via `LD_PRELOAD`
   - Owns the only fd/mmap resource ledger and emulated syscall state; links the `runtime` target but stays outside `runtime/`

4. **`agent/`** - Top-level library injected into target processes (`bpftime-agent`)
   - Injected via `LD_PRELOAD`; links the `attach/` implementations and the `runtime` target but stays outside `runtime/`

5. **`attach/`** - Event attachment mechanisms
   - `common/` provides shared attach helpers and native headers
   - `frida_uprobe_attach_impl/`: Dynamic instrumentation via Frida
   - `syscall_trace_attach_impl/`: Syscall interception
   - `nv_attach_impl/`: CUDA/GPU event attachment

6. **`bpftime-verifier/`** - Safety verification
   - Wraps PREVAIL verifier for userspace
   - Optional kernel verifier integration

6. **`tools/fuzz/`** - libFuzzer harnesses (e.g. `bpftime_map_ops_fuzzer`); built only with `-DBPFTIME_ENABLE_FUZZING=ON` and replayed through the runtime unit tests

### Key Architectural Patterns

1. **Shared Memory Architecture**: Currently uses `boost::interprocess` for zero-copy IPC between processes; per the 2026-12-18 runtime redlines (#1280) this is the legacy substrate under active replacement with preallocated flat shared-memory mappings, so no new dynamic Boost containers or runtime shared-memory allocations may be added.
   - Central `handler_manager` registry in shared memory
   - File descriptor abstraction for kernel compatibility
   - Shared-memory objects are constructed through `bpftime::shm_construct` / `bpftime::shm_find_or_construct` (`runtime/include/bpftime_shm_safe.hpp`), where `shm_safe_type<T>` rejects `virtual` functions/`vptr`, raw/member pointers (including `mmap` addresses and `CUcontext`/`CUstream` handles), C++ references, and process-local STL heap containers or `std::mutex` at compile time, and `shm_init_ctx` prevents constructors from storing `managed_shared_memory &`. Plain `int` OS file descriptors pass C++ integer traits and are forbidden inside SHM objects by review rule; per-process OS/driver handles belong in `.bss` tables outside SHM.

2. **Handler Pattern**: All eBPF objects (programs, maps, links) managed through handlers
   - Consistent interface for create/destroy/access
   - Enables cross-process object sharing

3. **Modular Attach System**
   - Backends register `Ops` with the runtime and prepare their own event contexts.
   - `attach/common` provides shared helper registration and target resolution.

4. **VM Abstraction**: Multiple VM backends through common interface
   - Switch between interpreter/JIT/AOT transparently
   - Extensible helper function registration

### Important Files and Interfaces

- `bpftime_runtime_rs.h (generated)`: Main runtime API
- `runtime/include/bpftime_shm.h`: Shared memory management
- `vm/vm-core/include/ebpf-vm.h`: VM interface
- `attach/common/include/attach_callback.h` defines the native callback interface.
- `syscall-server/syscall_server_main.cpp`: Top-level syscall emulation entry

### Development Workflow

1. **Adding new functionality**: Check existing patterns in similar components
2. **Testing**: Add unit tests in component's test directory
3. **eBPF programs**: Use standard clang/libbpf toolchain, test with both userspace and kernel
4. **Performance**: Consider shared memory overhead, prefer batch operations
5. **Benchmark and performance impact**: Every pull request includes a benchmark (master vs. the change, same machine and build options, with a multi-thread or multi-process run when a lock or shared state is touched) and a performance impact analysis of the hot paths it touches, in the section the PR template provides. The CI `Benchmarks` workflow runs on different runners from build to build, so its absolute numbers do not replace a same-machine comparison.

The architecture prioritizes performance (bypassing kernel), compatibility (same APIs as kernel eBPF), and extensibility (modular design for new features).

## Host-process safety invariants

Code loaded into a third-party process through `LD_PRELOAD`, runtime
injection, or a breakpoint/trap is a guest of that process. The host process
must keep running with its own semantics whenever bpftime itself fails. Every
invariant below is a review requirement: a change that weakens one must update
the tracking entry and the regression coverage in the same pull request.

1. **Never terminate the host.** No bpftime initialization, configuration,
   allocation, attach, or execution path may call `exit`, `_exit`, `abort`,
   `terminate`, or otherwise end the host because of an internal error.
   Return or record the error and disable only the affected bpftime
   operation. No C++ exception may cross an exported C or interposition
   boundary: under the 2026-12-18 zero-exception redline (#1281,
   `-fno-exceptions`) errors return explicit error codes, and the only
   residual `catch` blocks are temporary narrow guards around legacy Boost
   allocation calls that fail open until `boost::interprocess` is removed.
   Tracked residual sites are
   collected under issue #605. The text-segment transformer's `exit(1)`
   sites were removed in #761, which now returns the failure and leaves the
   untransformed segment running. Every `bpftime_shm` construction seeds
   the process-local `local_runtime_config` from the environment, so
   `get_runtime_config()` never dereferences an empty `std::optional` when
   no shared config exists.
2. **Fail open to the host operation.** When an interposed call, shim, or
   attach cannot be serviced, fall back to the original libc/syscall
   behavior (or skip the affected probe) instead of failing the host call.
3. **Leave host standard streams untouched.** Do not write to, close,
   redirect, or flush the host's stdin, stdout, or stderr unless the user
   explicitly selected console output (`BPFTIME_LOG_OUTPUT=console`). Route
   diagnostics and `bpf_trace_printk` through the configured bpftime sink;
   a sink setup failure falls back to a silent sink. A residual
   initialization-logging path is tracked under issue #692. When stdout is
   redirected and CI ends the process with an uncatchable `SIGKILL` timeout,
   fully-buffered output printed only after the run loop is lost; examples
   must emit their required contract output inside the loop and flush it
   (as in #799).
4. **Preserve host signal disposition.** Never replace a host signal handler
   without chaining to it or restoring the previous disposition. Trap/SIGTRAP
   handlers forward signals that do not originate from our breakpoints.
   Process-wide SIGSEGV handling for protected memory copies is opt-in,
   scoped to the protected-copy window, and rethrows faults that occur
   outside the window to the previous disposition.
5. **Fault-safe host memory access.** Helpers that dereference host pointers
   (`bpf_probe_read*`, `bpf_probe_write_user`, stack unwinding) must never
   dereference an unchecked pointer. A safe backend (`process_vm_readv`/
   `process_vm_writev`, a scoped signal-recovery backend, or a bounded stack
   snapshot) must be selected at build time; the bare-`memcpy` backend is an
   explicit, named opt-in for controlled benchmarks, never a silent default.
   Faults are reported as `-EFAULT`, never as a host crash. See the
   "Host memory access safety" section of `runtime/README.md`.
6. **Validate attach inputs against mapped extents.** Resolved hook
   addresses must be bounds-checked against the target module's mapped
   ranges before a trampoline is installed; malformed attach specs are
   rejected through the normal failure path. Tracked under issue #716.
7. **Admission of untrusted programs.** eBPF programs are externally
   supplied code. Where a verifier or helper whitelist exists, programs
   that fail it are rejected at load/link time; a rejected helper is never
   replaced with a silent no-op (load-time rejection of unregistered helper
   calls is implemented in #705). JIT compilation required for
   signal-context execution finishes before a probe is armed. The verifier
   is currently opt-in (`ENABLE_EBPF_VERIFIER`, default OFF); when built,
   it checks tracepoint, socket-filter and `BPF_PROG_TYPE_KPROBE` loads
   (libbpf kprobe, uprobe, USDT and GPU probes). Deployments built without
   it must treat probes as trusted (issue #699).
8. **Restore global host state and release resources.** CPU affinity,
   signal masks, page permissions, and dynamic linker state touched by
   bpftime are restored on every exit path. Neither `agent` nor `syscall-server` unlinks `/dev/shm/<name>` on exit,
   and `runtime/` creates no `/tmp/bpftime-shm-*.lock` or other non-SHM
   files; SHM is reset at the next idle `open_server_shm` startup or removed
   explicitly via `bpftime remove` (supersedes #701, #597, #639, #935, #1950;
   see `DECISIONS.md`, 2026-12-25). A forked child must stay inert until `execve`: stale
   Frida/shared-memory state in a single-threaded child can crash after a
   multi-threaded fork; the fork-guard behavior is covered by the bpftrace
   TRACE/INFO matrix in #802.
9. **Regression coverage is part of the invariant.** Each invariant needs
   a test that fails when it is violated: host exit status and default
   stdio silence under shm exhaustion, bad-pointer survival for every
   probe-read backend, signal chaining, attach bounds, and admission
   rejection. CI must observe the instrumented victim's real exit code;
   a victim segfault is a hard failure, never a retried flake
   (issue #743).

## `LD_PRELOAD` Production Safety Redlines

The agent is injected into arbitrary host processes, including short-lived
child utilities (`sh`, `sed`, `grep`, `awk`, `date`, `gcc`, `nvcc`) that
inherit `LD_PRELOAD`. These redlines extend the host-process safety
invariants above with hot-path and injection constraints; a change that
weakens one must update its tracking entry and regression coverage in the
same pull request.

1. **Zero-allocation early process admission.** Agent constructors must
   support a fast, zero-allocation early exit before touching shared memory,
   the logger, or Frida, so inherited injection never slows or breaks
   unrelated child utilities.
2. **Hot-path "Four Zeros", zero exceptions (`-fno-exceptions`), `runtime/` `std::` allowlist (zero heap containers), zero lock poisoning, zero internal `errno` mutation, minimal code.** Across `runtime/` and `attach/`: (a) zero C++ exceptions (`throw`, `<stdexcept>`, `try/catch` for error handling — return explicit error codes, use `std::get_if` instead of bare `std::get`, #1281, to be enforced via `-fno-exceptions` in #1315); (b) flat preallocated storage mapped once at setup — zero runtime dynamic allocation/deallocation, zero `std::` container data structures (`std::unordered_map`, `std::map`, `std::set`, `std::list`, `std::deque`, `std::vector`, heap `std::string`, `std::shared_ptr`, or `static` heap containers with `__cxa_atexit` destructors) in `runtime/`, and zero dynamic Boost `segment_manager` allocations (actively replace `boost::interprocess`, #1280); non-allocating, trivially destructible `std::` value/view primitives (`std::array`, `std::span`, `std::string_view`, lock-free `std::atomic`, trivial `std::optional`/`std::variant`, `<charconv>`) are allowed and preferred over raw C arrays and raw `(ptr, len)` pointers, using explicit bounds checks with `[]`, `has_value()`/`*opt`, and `std::get_if` (avoid `.at()`, `.value()`, and throwing `std::get`, tracking #1315); (c) prefer lock-free atomics and process/thread-local tables (#1282), zero non-robust cross-process locks, zero ad-hoc `std::mutex` in `runtime/`, and zero lock poisoning; (d) **zero unapproved active syscalls** (`write`,
   `read`, `socket`, `connect`, `sendmsg`, `recvmsg`, `open`, `mmap`,
   `eventfd`, etc.), **zero internal `errno` writes**, and **zero host `errno` save/restore wrappers** (`saved_errno`, `errno_guard`, `host_errno_guard`) across `runtime/` and `attach/` — return negative error codes directly instead of mutating `errno`, do not save and restore host `errno` at injection/helper/trampoline/syscall-server paths (sole exception: `syscall_trace_attach_impl::dispatch_syscall()` restores it once around its callbacks, #1407), and convert `-rc` to `errno = -rc; return -1` solely at the outermost `syscall-server/` POSIX emulation edge (both to avoid latency/blocking
   and to prevent `syscall_trace`/seccomp recursion or sandbox traps). Keep `runtime/` code as small as possible. Only
   maintainer-approved exemptions recorded in `DECISIONS.md` are permitted
   (contended/`EOWNERDEAD` `PTHREAD_MUTEX_ROBUST` `futex`; `process_vm_readv`
   for probe reads in the default build (`ENABLE_PROBE_READ_CHECK`), once per
   miss of the configured per-event read-ahead window and once per read outside
   an event; `process_vm_writev` once per `bpf_probe_write_user`
   (`ENABLE_PROBE_WRITE_CHECK`); one-time
   cold TLS/`.bss` identity initialization, and userspace vDSO
   `clock_gettime`). Prefer preallocated fixed-size lock-free atomics (L0, e.g.
   fixed atomic PID arrays, `epoch_state` atomic session counter, `ARRAY`, `PERCPU_ARRAY`,
   `PERF_EVENT_ARRAY`, `BLOOM_FILTER`, and lock-free `HASH` / `PERCPU_HASH`
   lookups; per-CPU maps and primary hash/array/bloom maps must never use a
   global `map_lock`). Host cross-process SHM locks use the Rust boundary
   proposed in `DECISIONS.md` for #1589. Only `runtime/src/sys/lock.rs` calls
   `pthread_mutex_trylock` / `pthread_mutex_*` (plus bounded relative-timeout
   `FUTEX_WAIT_PRIVATE` / `__ulock_wait`) and handles robust owner recovery on Linux.
   `runtime/src/shm/lock.rs` owns timed and bounded trylock dispatch.
   Native callers use the generated C ABI. Unbounded blocking locks
   (`pthread_mutex_lock`, `sys::lock::lock`, unbounded `Mutex::lock()` /
   `RwLock::read()` / `RwLock::write()`, `Condvar`, `Barrier`, `Once`, `OnceLock`,
   `LazyLock`), `std::sync::{Mutex, RwLock}`, parallel host lock wrappers, custom
   spinlocks, and Boost interprocess mutexes are forbidden in production code and
   enforced by `.github/scripts/check_rust_style.py` (process-local host locks
   reuse `runtime/src/sys/lock.rs::{BoundedLock, BoundedOnce, try_with}`).
   GPU/PTX device spinlocks are out of scope.
   Adding any new lock, new lock callsite, or changing any existing lock in the
   L0–L3 inventory requires recording the explicit reason in `DECISIONS.md` and
   obtaining prior maintainer approval. On Linux, all SHM mutexes, including
   `map_lock`, recover without poisoning. Preallocate shared structures and
   keep updates crash-safe even when the writer dies mid-operation.
3. **No hijacking host global resources in constructors.** Never clobber
   host signal handlers (e.g. `SIGUSR1`); do not spawn unsolicited background
   threads under `LD_PRELOAD`; avoid reentrant `malloc`.
4. **`fork()`/`exec()` safety.** All internal fds (shared memory, eventfd,
   sockets) set `O_CLOEXEC`/`SOCK_CLOEXEC`; process-local locks
   (`ctx_mutex`, `detach_mutex`, logger) must not deadlock the child after a
   multi-threaded `fork()`.
5. **Static TLS reentrancy guard.** Uprobe/hook entrypoints use static
   (`initial-exec`) TLS recursion guards — no dynamic TLS allocation — to
   block hook->libc->hook recursion and signal-handler reentrancy.
6. **Strict glibc baseline and hidden visibility.** Keep injected `.so`
   binaries on a low glibc baseline (e.g. 2.17) and hide internal
   C++/Boost/spdlog/Frida symbols (`-fvisibility=hidden`) so they never
   collide with host CUDA/PyTorch/LLVM symbols.
7. **Silent stdout/stderr by default.** Never emit `[info]` logs to the
   target process stdout/stderr by default; it breaks `$(cmd)`
   command-substitution pipelines.
8. **Fail open, zero blocking.** On unavailable shared memory, a full
   ringbuf, or an `ENOTRECOVERABLE` mutex, degrade cleanly and skip tracing:
   never block indefinitely, never `abort()`, never alter the host exit
   status. Constructor/`__libc_start_main`/`SHM_OPEN_ONLY` init paths must
   never use `sleep`/`usleep`/`nanosleep`/`sleep_for` polling retries,
   unbounded `flock(LOCK_EX)`, or untimed IPC socket waits (`SO_SNDTIMEO` /
   `SO_RCVTIMEO` + `MSG_NOSIGNAL` are mandatory); use non-blocking acquisition
   and move startup ordering into the external CLI/orchestrator.

## Maintainer decisions

Design and process questions the maintainers have settled are recorded in
[`DECISIONS.md`](DECISIONS.md), newest first, each with its date, its pull
requests and the maintainer's words verbatim. **Read it before starting a
change.** Authors and reviewers check every pull request against it. A pull
request that reverses an entry is a design problem until a maintainer decides
again, and that new decision is added to `DECISIONS.md` before or in the change
that relies on it.
Against that record, every `DECISIONS.md` entry MUST quote the human author or
maintainer verbatim in a `>` blockquote IMMEDIATELY FIRST after its
`- **YYYY-MM-DD: ...**` title line and before any technical summary or
follow-up bullets; AI summaries, paraphrases, or automated closing comments
are not valid quotes. This is enforced by
`.github/scripts/check_pr_template.py --decisions DECISIONS.md`.

## Rust `no_std` boundary

Every workspace Rust crate except `tools/cli/` must remain `#![no_std]` in
production code and must not use `std::` APIs. `extern crate std` is allowed
only in test modules, integration tests, examples, build scripts, explicitly
test-only fixtures, and the canonical
`#[cfg(any(feature = "std", panic = "unwind"))] extern crate std` panic-runtime
boundary in `vm/vm-core`. `tools/build/` is also std-only because it is a Cargo
build helper. The temporary `attach/nv_attach_impl/` exemption is removed by the
companion NVIDIA conversion. `.github/scripts/check_rust_style.py` enforces
this with a tree-sitter AST rule and its `--self-test` cases.

The `bpftime_runtime`/`bpftime_vm` `std` Cargo feature is reserved for the CLI,
the excluded optional host LLVM AOT compiler feature (`syscall-server/aot`
`llvmbpf-compiler`, which links `libLLVM`), and `[dev-dependencies]` test builds;
do not enable it from injected runtime or attach libraries. The Makefile builds
the no_std library packages before the CLI so Cargo feature unification cannot
turn injected artifacts into `std` builds. `bpftime-verifier` is host-only CLI
tooling and is invoked out of process as `bpftime verify --framed`; it must not
be linked into `libbpftime-syscall-server.so`, `libbpftime-syscall-backends.so`,
or any injected library.
`.github/scripts/check_rust_style.py` enforces the `bpftime-verifier` dependency
boundary. `.github/workflows/test-tools.yml` and
`runtime/tests/symbol_gate.rs` fail on `rust_begin_unwind`,
`__bpftime_nostd_panic_forbidden`, `core::panicking`, and `std::` symbols in the
injected libraries and runtime archive.

## Trap and RISC-V backend constraints

Trap callbacks execute inside SIGTRAP. Runtime-managed BPF links must reject
programs whose concrete helper implementations have not been audited as
async-signal-safe, and must finish JIT compilation before arming a probe.
Other attach backends retain their existing helper support. Never replace a
rejected helper with a silent no-op. Native/opaque callbacks are responsible
for satisfying the same signal-safety contract themselves.

RISC-V trap validation must include a real 4-byte instruction at an address
congruent to 2 modulo 4, with assertions on both instruction width and the
three-phase write counter. Test late dlopen after worker threads already exist,
and permission failures during arm, disarm and rollback. QEMU results do not
establish native concurrent patch/restore behavior.

## Repository Documentation

Keep cross-cutting constraints in this file; keep detailed component design
next to the code in that component's `README.md`
(see `attach/trap_uprobe_attach_impl/README.md` for the established format,
including its Host process contract section). Do not add any file or
directory at the top level of the repository, and do not change the
top-level `README.md`; new files and directories go under an existing
top-level directory. Do not commit pull-request review artifacts.

## Syscall Interception and Seccomp Layering

Syscall interception has three independent layers. Keep them physically
separate; do not merge mechanisms that intercept at different points.

1. **`syscall-server/` - the fake kernel.** It owns the only
   fd/mmap resource ledger and emulated syscall state. Anything it does not
   emulate must fall through to the real syscall (`call_original()`). It does
   not include any `attach/` header and must stay buildable without the agent.
   When it needs seccomp, it implements its own small, self-contained seccomp
   hook inside this directory; it must not reach into an attach implementation.
2. **`attach/` - BPF event sources.** Each attach mechanism is a module under
   `attach/` that is linked into `bpftime-agent` (see
   `agent/Cargo.toml`); attach implementations are not standalone
   shared objects. A seccomp-based attach mechanism lives in its own
   `attach/seccomp_attach_impl/` module and is linked into the agent like every
   other attach impl. It produces events for BPF programs and reaches the fake
   kernel only through the `get_call_hook()` / dispatcher function-pointer seam,
   never by linking `bpftime-syscall-server` directly.
3. **`attach/text_segment_transformer/` - Frida/libc binary rewriting only.**
   It exists solely because the Frida trampoline must run before the agent and
   hijack `__libc_start_main`. Seccomp code does not belong here; do not add
   seccomp filters, workers, or resource tables to this module.

The two seccomp implementations are deliberately separate because they serve
different masters: the syscall-server version intercepts to emulate resources
without an agent; the attach version intercepts to feed BPF callbacks inside
the agent. Do not unify them into one shared implementation.

Cross-layer coupling is allowed only through the existing function-pointer
seam (`get_call_hook`/`set_call_hook`). No new link dependency or `#include`
may cross the syscall-server / attach boundary.

## Single-Purpose PRs, Minimal Change, Anti-Over-Engineering & Anti-Over-Testing

- **Requirement source and mechanisms up front.** Every pull request must open
  with `## Requirement Source (Verbatim Human Quote)` as its first section,
  quoting the human author/maintainer verbatim in a `>` blockquote (or citing
  concrete autonomous bug-fix evidence for zero-scope-expansion crash/race/CI
  fixes), and must include a `## Mechanisms & Simplicity` section. A verbatim
  human quote does not require a public issue or comment link and may be
  phrased as a question; do not block review solely on quote provenance or
  phrasing. Ship zero unnecessary caches or copies, add no unit tests purely
  for config/flag/env defaults or parsing, and keep cleanup/removal PRs
  net-negative lines with zero tombstone tests.
- **One PR, one thing (strictly no `and` bundling).** Every pull request must
  solve one independent root cause or deliver one cohesive capability (together
  with its own regression coverage and corresponding documentation). Never
  bundle two orthogonal changes that can be built, tested, merged, and reverted
  independently into a single PR (for example, combining a dependency update
  with runtime behavior changes, mixing two distinct bug fixes or refactors, or
  coupling a runtime/attach fix with unrelated CI workflow expansion). If a PR
  title needs `and` to join separate topics or its diff spans independent
  subsystems, split it immediately into separate atomic PRs against `master`.
- Make the smallest change that satisfies the task. Prefer deleting dead or
  duplicated code over adding new code.
- Do not modify files unrelated to the change. A refactor that moves a module
  must touch only that module, its build target, and the docs describing it;
  leave neighboring modules, formatting, and unrelated call sites untouched.
- Do not duplicate state or helpers that already exist in another layer. In
  particular, never keep a second fd/mmap ledger outside `syscall-server`.
- Before introducing a structure, enum, or register-layout type, check for an
  existing shared definition and reuse it instead of declaring a parallel one.

- Target single-purpose diffs of roughly 50-100 lines of production code where
  feasible. If a fix genuinely needs a larger diff, state the reason and the
  minimal scope in the pull request description.
- Do not introduce speculative abstractions, configuration or environment
  variable matrices, new shared-memory data structures, or new shared libraries
  (`.so`) unless a reproduced problem strictly requires them. Every new
  component must trace to a concrete failure mode or requirement. In
  particular:
  - **No speculative symmetric teardown/GC or hypothetical edge-case queues**
    when only forward/lazy attachment or insertion is needed and no real
    production caller exercises runtime removal or duplicate-target queuing;
  - **No test-only control-plane/IPC backdoors** (never add IPC commands,
    sockets, flags, or production overloads that stay off or uncalled in
    production solely to drive unit tests);
  - **No parallel rewrites of already-idempotent paths** (check whether the
    existing initializer/lookup already skips instantiated entries before
    writing a new `reconcile_*` or `refresh_*` state machine).
- Do not over-test, **do not add a new test file when an existing one covers
  the module**, and **forbid unnecessary mock tests**. When modifying existing
  production code, fold new test cases into the existing test file covering
  that module (for example
  `tools/cli/test_cli.cpp`, `syscall-server/test/test_*.cpp`, or
  `bpftime-verifier/test/simple.cpp`) rather than creating new standalone
  Python scripts or single-case `.cpp` test files; only create a new test file
  when strictly required or when introducing a new production code file. Add
  concise, high-signal regression tests that exercise the real `bpftime` binaries,
  shared-memory maps/handlers, attach paths, and target programs directly. Never
  write fake CLI/script stubs, slice production scripts with `sed`/`awk`, assert
  on source text via regexes in place of execution, or build mock harnesses
  where the real component can run; reserve fault injection strictly for crash
  or kernel conditions (such as `fork` + `SIGKILL`/`SIGSEGV` mid-lock) that
  cannot be reproduced deterministically otherwise. Do not re-test wiring,
  incidental defaults, or behavior that already has coverage.
- **Prefer upstream suites over large hand-written tests for general BPF
  behavior.** Delegate general BPF ISA, verifier, map and helper semantics, and
  baseline performance to the upstream Linux kernel
  `tools/testing/selftests/bpf` suites, `bpf_conformance`, unmodified
  `bcc`/`libbpf-tools`, and `microsoft/bpf_performance` (tracking #1216),
  instead of re-encoding them in large self-written Catch2 suites. Keep
  self-written Catch2 tests in `syscall-server/test/` strictly to
  `bpftime`-specific userspace boundaries the kernel suites cannot cover —
  shared-memory layout and crash recovery, `LD_PRELOAD` zero-allocation
  hot-path redlines, dead-owner recovery, cross-process races, and Frida/trap
  attach mechanics — and keep each one short and lean.
- **Start implementing directly; merging a new mechanism requires maintainer agreement.**
  Do not ask or block before writing code — once a direction is given, start
  implementing and submit changes directly as pull requests (an issue is not a
  prerequisite). For a new lock or synchronization primitive, a new
  shared-memory layout or attach path, a new thread, constructor, environment
  variable or protocol, describe the design and open questions in the pull
  request; merging a new mechanism still requires maintainer agreement (a
  maintainer's pull-request or issue comment is sufficient).
- **Alternative designs in reviews are options.** A review that suggests a
  different design writes it as an option for the maintainers to choose, not
  as a fix the author must make. Until a maintainer chooses it, it does not
  block the pull request, and once chosen it is recorded in `DECISIONS.md`.
- **Anti-ratchet simplicity gate.** Never add a persistent cache, hash table,
  or cross-call state machine unless a measured end-to-end bottleneck proves a
  stateless fix is too slow. If review finds edge cases in a cache or state
  machine added in the same pull request, delete the cache and fall back to the
  stateless implementation instead of extending it with more flags, arrays, or
  edge-case tests.
- **Test leanliness gate.** Never copy-paste more than 30 lines of test
  harness boilerplate between test cases; extract one shared helper in the
  existing test file, and keep the test diff proportional to the production
  diff.

Before opening or updating a pull request, self-review against this checklist:

1. Does this PR do strictly one thing (no independent changes bundled with
   `and` across unrelated files or subsystems)?
2. Is there any over-engineering (speculative abstractions, unused config knobs,
   unrelated refactors)?
3. Is there any over-testing or any unnecessary mock test (fake stubs, script slicing, source-regex checks, or mock scaffolding in place of real execution)?
4. Can more than half of the diff be cut while still fixing the root cause?
5. Are any new shared libraries or cross-process state strictly necessary?
6. Does it reverse an entry in `DECISIONS.md`, or attempt to merge a new
   mechanism without maintainer agreement?
7. Does the PR open with `## Requirement Source (Verbatim Human Quote)`
   quoting the human author/maintainer verbatim (or concrete autonomous
   bug-fix evidence) and include `## Mechanisms & Simplicity`, with no
   config/default-only unit tests and net-negative, zero-tombstone cleanup
   diffs?
