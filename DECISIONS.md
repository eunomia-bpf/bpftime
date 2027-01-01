# Maintainer decisions

## Verbatim human quote first (enforced by CI)

> 必须是原话，不允许非原话写，上下文你可以补充 context

Every entry quotes the human author or maintainer verbatim in a `>`
blockquote immediately after its `- **YYYY-MM-DD: ...**` title line, before
any context or follow-up bullets. AI summaries, paraphrases, or automated
closing comments are forbidden; optional technical context may follow after
the blockquote. This is enforced by
`.github/scripts/check_pr_template.py --decisions DECISIONS.md`.

Newest first. Read before starting a change. A pull request that reverses an
entry is a design problem until a maintainer decides again. Every entry quotes
the maintainer verbatim; changing a decision means adding a new entry.

- **2026-12-31: all non-CLI Rust crates are `no_std`**
  > 我们整个仓库，除了命令行工具以外，不能有任何的 std。全部改掉。
  > 但是既然我们是 bare metal 和 dGPU 里面的，你就不能乱用 std。
  > 不允许关掉这些东西，当然要解决所有 panicking 的东西，我们整个仓库是不是禁止任何 unwrap 和 panicking 的
  > 固定容量平铺数组 为啥不用 runtime 的？或者，verifier 要不要直接变成一个 cli，不是link进去？

  Every workspace Rust crate except `tools/cli/` and the host-only `bpftime-verifier` crate stays `#![no_std]` with no `std::` API use in production code. The optional `bpftime_runtime`/`bpftime_vm` `std` Cargo feature is enabled only by the CLI, by the excluded optional host LLVM AOT compiler feature (`syscall-server/aot` `llvmbpf-compiler`, which links `libLLVM` and `std`), and by `[dev-dependencies]` for std test harnesses; the only production `extern crate std` is the canonical `vm/vm-core` panic-runtime gate behind that feature. `attach/nv_attach_impl/` remains temporarily exempt while its companion conversion lands. `bpftime-verifier` is clean host-CLI `std` tooling and runs out of process as `bpftime verify --framed`; it is not linked into `libbpftime-syscall-server.so`, `libbpftime-syscall-backends.so`, or any injected runtime/agent/attach library. `syscall-server` builds a filtered environment and bounded socket transport to spawn the CLI, frames only the section and BPF instructions, and the CLI loads helper groups and map descriptors from shared memory before verifying; it reports the CLI's captured verifier stderr. `.github/scripts/check_rust_style.py` rejects `std::` paths, ungated `extern crate std`, `bpftime_runtime`/`bpftime_vm` `std` feature activation outside those host boundaries, and any production crate outside `tools/cli` declaring `bpftime-verifier`; tests, examples, and the temporary NVIDIA exemption remain allowed.

- **2026-12-30: remove `sys::lock::lock` and forbid unbounded or unapproved lock primitives**
  > runtime/src/sys/lock.rs::lock(word, owner)。 是啥??? 为啥会有这个? 这个要不要删掉? 本身就不应该任何会引起死锁的 lock 吧? 尤其是 runtime 里面
  > 必须删掉, 而且我们也要确保整个仓库不能出现任何除了 approve 以外的锁源于. 用 try lock 那一套. 禁止任何无解说, 原味改动, 包括依赖哭比如说 verihook 也要升级和🪞
  > 禁止
  > 把 attach/nv_attach_impl/ 剩下的 6 把 Mutex/RwLock？为啥有 mutex？当然合并

  `runtime/src/sys/lock.rs::lock` (and `WordGuard`), `syscall-server`'s process-local
  `INNER_LOCK` and blocking `synth_dir` lock, and all `std::sync::{Mutex, RwLock, Once,
  OnceLock, LazyLock, Condvar, Barrier}` and unbounded blocking `.lock()` / `.read()` /
  `.write()` calls in production Rust code are removed. `runtime/src/sys/lock.rs::wait_while`
  uses bounded relative timeouts and slice caps rather than infinite futex/ulock waits.
  `synth_dir` reuses `wait_while`/`wake` for one-time per-PID directory creation while synthetic
  file generation runs lock-free via temp file and atomic `rename`. Outer-map inner-fd replacement
  (`ARRAY_OF_MAPS` / `HASH_OF_MAPS`) runs atomically via `map_swap` over the existing `apply_safe`
  path (`AtomicI32::swap` and bounded `ShmLock`). All process-local host locks in `nv_attach_impl`
  (removing `REGISTER_LOCK`, `ACTIVE`'s outer `Mutex<Option<Arc<...>>>`, and `lib.rs::{bounded,
  acquire}`) are unified onto `runtime/src/sys/lock.rs::BoundedLock` (zero-init, fork-safe
  reader-writer lock backed by bounded private futex/ulock) and `BoundedOnce` (backed by
  Lean-verified `init_once`, which also replaces parallel `Bss`/`AtomicPtr` once caches in
  `dispatch` and `syscall-server`). `perf_event` reuses `runtime::try_with`, and
  `kernel_user_map` guards its non-blocking claims with PID-tagged `DropGuard`s. The
  `third_party/bpftime-inline-hook` (`verihook`) submodule is upgraded to `e5f94c9` (bounded
  `BoundedMutex`, verified call allowlists, and zero unbounded loops), and
  `.github/scripts/check_rust_style.py` enforces this zero-`std::sync`-lock allowlist across all
  production Rust code via tree-sitter AST checks.

- **2026-12-28: keep `perf_event` on-CPU only** (supersedes 2026-12-19 #1356).
  > bpftime perf 启动 on cpu 的时候不应该采集 off cpu 的吧? off cpu 应该是 bpf iter 来做的?
  > wall 这个应该单独开一个 PR 删掉, 并且应该要支持在 bpf iter 的时候采样? 说说是吧?

  Software `PERF_COUNT_SW_CPU_CLOCK` and `PERF_COUNT_SW_TASK_CLOCK` perf-event sampling in
  `attach/perf_event_attach_impl/` is strictly kernel-faithful on-CPU sampling via Linux
  `perf_event_open`. This supersedes the 2026-12-19 #1356 combined on-CPU and out-of-process
  wall-clock default: out-of-process `/proc/<tid>/syscall` wall-clock polling (`sample_wall`,
  `wall_registers`, executable-range caching, and AArch64 `strip_pac` / `leaf_lr` frame recovery)
  is removed from `attach/perf_event_attach_impl/`. Off-CPU / blocked-thread sampling belongs in
  `bpf_iter` task iteration rather than `perf_event`.

- **2026-12-28: raise bounded syscall-origin trylock attempts to 65,536**
  > 调大 syscall-server（from_syscall = true）的 pthread_mutex_trylock 尝试次数——非常合理，而且应该做 就这样做, 试试?
  > 另外自旋能不能最大 65536?

  Syscall-origin hash, LRU, LPM, queue and segment control-path acquisitions
  use at most 65,536 bounded `pthread_mutex_trylock` attempts. Probe-helper map
  mutations retain 16 attempts, and spin delays after the first 16 iterations
  stay at one `spin_loop()` per attempt.

- **2026-12-24: keep all generic SHM concurrent data structures and locks inside `runtime/src/shm/`**
  > 直接用现有的 runtime/src/shm/ 做通用 SHM 并发数据结构层，把 runtime/src/map/ 退化成极薄的 BPF 语义适配层：对，明确记住，不允许其他自己做数据结构。也不允许除了我们指定的原语以外其他自己造锁。这样验证也简单

  `runtime/src/shm/` is the single home for reusable SHM concurrent data structures (one shared ring buffer and one shared SHM hash table) and approved lock primitives (`shm/lock.rs`, `sys/lock.rs`). `runtime/src/map/` stays a thin BPF map semantics adapter. No other module may roll its own concurrent data structure or custom lock primitive outside these designated primitives, keeping both implementation and Lean 4 formal verification single-source and tractable.

- **2026-12-24: forbid gaming line counts by stripping blank lines, comments, or counting generated artifacts**
  > 去空行注释以后记住都不算，空行注释恢复
  > 明确通知所有人禁止头间耍滑

  Line-count reductions must come strictly from real hand-written production code logic (removing redundant mechanisms, state machines, or duplicated logic). Stripping blank lines or useful comments, deleting tests, altering `rustfmt` rules, or counting regenerated artifacts toward a hand-written LOC target is forbidden; stripped blank lines and comments must be restored.

- **2026-12-24: forbid patching kernel tests or examples and forbid new background mechanisms**
  > 去补充机制，不允许改 kernek test。
  > 记录，严格禁止改kernel test，或者对任何example 打补丁导致和上游不兼容。如果现在有任何类似的都砍掉
  > 要写进 decision 和 pr check。包括禁止任何后台机制，包括我说的别的

  Upstream Linux kernel selftests and upstream-compatible examples must build and run unmodified (no source patches, no CI `sed -i`/`patch` rewrites, no custom compiler flags such as `-fpatchable-function-entry=5`). When a test exposes a runtime or hooking gap, fix the runtime or hooking library instead of altering the test. Production code under `runtime/src/` and `attach/*/src/` must not introduce unapproved background threads, daemons, or helper mechanisms. Enforced by `.github/scripts/check_pr_template.py`.

- **2026-12-24: forbid changing rustfmt rules to compress line counts**
  > 03 你觉得还能怎么不牺牲fmt和可读性压缩？禁止任何修改 fmt 规则

  Code size reductions must come from eliminating redundant logic and unnecessary state machines, never from adding or editing `rustfmt.toml` / `.rustfmt.toml` or inserting `#[rustfmt::skip]` to squeeze formatting. Enforced by `.github/scripts/check_pr_template.py`.

- **2026-12-24: enforce uniform Rust-to-Lean 4 formalization across all layers including FFI**
  > inline hooj 还有啥问题；形式化怎么接入，要按照inline hook 一样的方式，必须是 rust lean 无界证明
  > 不。我要求任何一行代码不管在哪里都必须一致的形式化规则，ffi 全部需要形式化，我前掉很多遍了，所有代码必须都要，没的补充完整。去补充形式化。
  > 我觉得以后不要有 core 和 ffi 的分别，重名名这些dir

  Formal verification follows the source-bound Rust-to-Lean 4 unbounded proof approach consistently across all code, including FFI and platform adapter layers, rather than leaving an unverified FFI split.

- **2026-12-23: default to inline hooks on Linux x86-64 and AArch64 (#1419 Phase 3)**
  > inline hook 默认也要做
  >
  > 然后以后目录布局也不允许大改。

  The agent defaults to `bpftime_inline_hook` (`verihook@c810276f`, with AArch64 `IH_LIVE` fixed by #1960 / #1900 and safe Rust API adopted in #1992) for entry, return, override and replacement probes on Linux x86-64 and AArch64. Default `IH_LIVE` only attaches to atomic prologues or single-threaded processes and returns `-EOPNOTSUPP` on multi-threaded non-atomic prologues so it never installs RT signal handlers or parks sibling threads, preserving the 2026-11-26 `Signals:` rule; `BPFTIME_INLINE_HOOK_QUIESCENT=1` remains fallback-only. Frida Gum stays opt-in on Linux (`--no-default-features --features bpftime_frida`) and remains the macOS default; Linux RISC-V defaults to trap probes. Both backend directories stay in place, and the CLI still uses Frida Core for injection.

- **2026-12-23: keep directory layout stable, keep ROCm, keep lock-free LPM trie, and keep single-purpose PRs**
  > 然后以后目录布局也不允许大改。
  > 我觉得不改目录布局但是每一个文件夹里面的都得清晰啊
  > rocm 不可以移除。
  > LPM trie 也很高频吧，也还是要尽可能无锁
  > 1899 只允许处理一个东西
  > 不要and

  Preserve the repository directory layout while keeping files within each folder clear and minimal; keep `attach/rocm_attach_impl/` intact (enforced by `.github/scripts/check_pr_template.py`); keep the hot-path `lpm_trie` lookup lock-free; keep every pull request strictly scoped to a single independent change.

- **2026-12-23: share one attachment context and merge identical points (#1893)**
  > 对，你来做，至少减少 500 行。attach 单 ctx，runtime 允许多个 prog attach 到同一个东西上面，自动合并相同的 attach point
  > 还是要支持比如说多个uprobe 挂在一个行数上面，不过是不是应该是runtjme 支持？

  One process-wide context supersedes the #1615 mutual destruction protocol. The runtime groups links by backend and parsed target. Removal returns `-EBUSY` during callbacks. Fork preparation still makes a bounded acquisition (128 attempts on `WRITER`). Only the acquiring thread releases it in the parent. The child resets the writer and retains the caller’s leases on success. On timeout it disables dispatch and drops the shared session without traversing incomplete lists.

- **2026-12-23: replace weak GPU symbols with backend registration (#1796)**

  > runtime/src/attach/owner.rs ... 最大设计违背（#1796 Wave 2）：最核心的通用 runtime/ 里硬编码了 16 个 GPU/CUDA 弱符号钩子 ... 干嘛还没解决? 现在就并行开!!!

  - This supersedes the December 19 weak linking decision for GPU hooks. The NVIDIA backend publishes its operations at load time. Built-in device maps remain independent of the external map opt-in.

- **2026-12-23: enforce Rust safety across the workspace**
  > 编译器的 warning 是不是可以开启？一堆 forbid 之类的也没必要，应该整个模块和编译器开启？

  Every member inherits `unsafe_code = "deny"` and `unsafe_op_in_unsafe_fn = "deny"`
  from `[workspace.lints]`. Scope exceptions to the boundary that
  needs them. Even there, unsafe operations require explicit blocks. This
  replaces scattered prohibitions and preserves the SHM lock policy in #1274.

- **2026-12-22: share Rust code through Cargo dependencies (#1836)**

  > code shared across crates MUST go through explicit Cargo crate boundaries and public Rust APIs, never reaching into another crate's private files via relative path attributes

  - Never use `#[path = "../..."]` or `include!("../...")` to compile another crate's source. This applies to build scripts and tests too. Same-package test modules remain valid.

- **2026-12-22: use built-in task BTF and process-private thread slots (#1792)**
  > Linux task_struct 的 BTF 偏移跨度最大 64 KiB, 我们干嘛一定要按照 Linux task_struct 的 BTF? 我们不能自己带一个 BTF 吗???
  > 是啊, 我们就要这样, 能删掉多少代码? 记住这个设计
  > tbss 那不是不应该放东西吗，我们讨论的是放在 bss 里面，很简单的机制
  > 4096, 但是总内存也需要显著减少
  > 以后也不允许增加机制, 减少可以
  > 把到处缓存的比如 pid tid cgroup 啥的收拢
  > 16384 呢?

  Serve compact built-in BTF at `/sys/kernel/btf/vmlinux` in userspace.
  `BPFTIME_RUN_WITH_KERNEL=1` passes through host BTF and `BPFTIME_BTF_PATH`
  takes precedence. Embed one 96-byte `TaskStruct` per slot in `THREADS[16384]`
  so direct and probe reads agree without publishing host offsets.
  With host BTF or a path override, helpers 35 and 158 return zero because
  external field offsets can exceed the compact task. Probe writes overlapping
  `THREADS` or `PROCESS` return `-EFAULT`.
  On Linux x86-64 the table reserves 5.5 MiB of demand-paged `.bss`, with
  zero file payload and zero RSS for untouched pages. Keep process identity
  in `PROCESS`, the claimed slot pointer in the 8-byte `.tbss` guard and one
  `after_fork()` reset. See [runtime storage](runtime/README.md#process-and-per-thread-state).

- **2026-12-21: remove the C++ host lock facade under #1599**

  > 禁止 cpp 存在，也禁止任何兼容
  > 至少减少 10000 行

  - Remove `runtime/include/robust_shm_mutex.hpp`. Native callers use the generated `bpftime_shm_lock_*` C ABI directly. This supersedes the C++ header path in #1274 and the RAII facade in #1589.
  - The #1274 cross-process lock approval gate moves to `runtime/src/shm/lock.rs` (acquisition policy) and `runtime/src/sys/lock.rs` (primitives and owner recovery). Changes to either file require explicit maintainer approval before implementation or merge. Retry bounds, timeout and recovery behavior stay unchanged.

- **2026-12-21: share one root workspace and lockfile** ([#1611](https://github.com/eunomia-bpf/bpftime/issues/1611)).

  > Add a root `Cargo.toml` `[workspace]` listing all Rust crates in the repository, sharing **one** `Cargo.lock` and **one** unified `[profile.release]` / `[profile.dev]` (`panic = "abort"`, consistent LTO and codegen-units). Remove duplicate per-crate `Cargo.lock` files and profile blocks.

  - **Exception to the 2026-12-15 top-level file rule** ([#1233](https://github.com/eunomia-bpf/bpftime/pull/1233)): the shared workspace requires `Cargo.toml` and `Cargo.lock` at the repository root. The exception covers only these two files. The rule still applies to every other top-level addition and to the root README.

- **2026-12-21: compile CPU programs in the syscall server and keep uBPF in the host**

  > Default in-host VM stays `ubpf`
  >
  > At `BPF_PROG_LOAD`, `syscall-server` AOT-compiles the BPF program to an AOT ELF/machine-code object and stores the raw AOT bytes in SHM (keeping main SHM strictly `PROT_READ | PROT_WRITE` NX — NEVER executable!).
  >
  > Traced host validates the untrusted SHM AOT payload bounds/headers, privately maps/relocates executable pages, and locks them `PROT_READ | PROT_EXEC` (W^X — never `PROT_WRITE | PROT_EXEC`).

  - `BPFTIME_LLVM_JIT` defaults to `OFF` for CPU builds. Device builds retain their compiler dependency. For CPU programs, `ON` statically links the `llvmbpf` Rust crate into the existing on-demand syscall server backend. This supersedes the in-host LLVM selection. The standalone AOT command and LLVM VM adapter are retired. Device compilation stays separate.
  - Publish bytecode and any native object together in the existing program slot. Programs without a supported object use uBPF. Disabling native execution keeps the interpreter path. A present but malformed object fails the load.
  - Trap callbacks require native code and a signal-safe bytecode audit. For server objects, also check each relocated helper implementation before arming. Without an object, use the uBPF JIT where available.
  - At load time the host checks a private snapshot, resolves only registered helpers and the map-value callback, and changes private code pages from RW to RX. Unload releases them. These checks protect the loader from malformed metadata. They do not authenticate native instructions. Only trusted producers may supply executable programs.

- **2026-12-21: serialize map-in-map descriptor ownership in #1639**

  > same statically initialized blocking Linux futex mutex (`AtomicU32::new(0)` + `FUTEX_WAIT_PRIVATE`/`FUTEX_WAKE_PRIVATE`, reusing the helper in `syscall-server/src/`!)

  - A process-local word protects lookup and replacement of owned descriptors and iteration on final close. Reusing the notifier's blocking algorithm with a separate word removes the first-use initialization race that could return `EBUSY` or interrupt cleanup. Shared-memory lock policy is unchanged.

- **2026-12-21: drain inline hook readers and bound fork preparation (#1615)**

  > `Site::destroyers`, parity-group reader draining, bounded fork acquisition, and `FROZEN` child teardown (`attach/src/inline_hook.rs:355-375,625-649`) changed the locking/teardown policy without recording an entry in `DECISIONS.md`.

  - As requested in #1629, this records the policy from #1615. A callback destroying its own context retires its links while it still pins the list. The low bit of `Site::destroyers` identifies the current group and the upper bits count waiting destroyers. Once all other readers drain, a parity change releases the group together so callbacks cannot wait on one another's pins.
  - Fork preparation makes a bounded attempt to acquire `CONTROL`. Only the acquiring thread releases it in the parent. On success, the child clears inherited waiters and retains only its own reader pin. On timeout, the child closes the gates and sets `FROZEN`. Destruction then clears matching atomic owners without traversing a possibly incomplete list.

- **2026-12-20: bound SHM mutex waits and move host SHM lock policy to safe Rust in #1589**

  > lock 也要完整优先改成 safe rust
  >
  > libc 可以也是必要的，但是 alloc 等等不安全的 feature 关掉？包括 lock 是不是也是 robost 的
  >
  > 都是 robost mutext？尽可能不 lock ，lock 的话也是 boud 的

  - In #1589, `runtime/include/robust_shm_mutex.hpp` becomes a thin RAII facade over the generated C ABI. This changes the 2026-11-26 single-header rule for host locks. The #1274 approval requirement remains in force. The policy in `runtime/src/shm/lock.rs` enforces `#![forbid(unsafe_code)]` and uses neither `std` nor `alloc`.
  - Only `runtime/src/sys/lock.rs` handles pthread mutexes. All Linux SHM mutexes, including `map_lock`, use `PTHREAD_PROCESS_SHARED | PTHREAD_MUTEX_ROBUST`. Both timed and immediate acquisition recover `EOWNERDEAD` with `pthread_mutex_consistent` without poisoning. Recovery cannot undo a partial data write. Darwin supports process sharing only.
  - L0 paths stay lock-free. Agent and BPF helper writes try at most 16 times, perf producers 128. Hash writers take one of 64 stripes at a time. A stopped producer must not stall a probe, so `ringbuf_reserve` uses the 16-attempt trylock and returns null on failure with zero `errno` writes.
  - Contended server, segment and initialization SHM mutexes use a 100 ms `pthread_mutex_timedlock` deadline on Linux and a 100 ms monotonic deadline with trylock and `sched_yield` on Darwin. A timeout skips the operation and increments `SHM_TRYLOCK_SKIPS`. This policy excludes process-local attach contexts and lifecycle file locks. (Superseded on 2026-12-22 by #1798: all SHM mutexes now use bounded pthread_mutex_trylock with 16 default retries and 1-255 per-caller u8 bound, removing timedlock and blocking waits.)

- **2026-12-20: make kernel-user maps opt-in for the preload library (#1574)**.

  > 正常来说我们的 agent so 只做 uprobe 也不需要链接 libbpf

  - Uprobes and Linux syscall tracing do not require libbpf. The preload library links the kernel-user map implementation only with `BPFTIME_AGENT_ENABLE_KERNEL_USER_MAP=ON` and libbpf enabled. The syscall server retains kernel-user map support when built with libbpf.

- **2026-12-20: safe Rust boundaries, bounded logging and compiler-native preload safety**.

  > ci 要确保通过并且修复
  >
  > 要确保符合设计红线
  >
  > runtime 里面的 cpp 要清零，尽可能都是安全 rust加上最小的生成的 c api。attach 里面uprobe 的部分和 agent 也要考虑
  >
  > print 也是
  >
  > logger 也不允许随意输出导致污染宿主或者chenbao磁盘。你想想咋设计，以及想想还有啥坑
  >
  > 这些都要记录进，最好通过编译器原生机制解决，保证 safet rust，也不要额外用啥扫描。

  - **Safe Rust boundary**: drive C++ in `runtime/` to zero; use safe `#![no_std]` Rust with a minimal generated C API owned by `runtime/src/ffi.rs`. Extend this direction to `agent/` and `attach/` uprobe components; the inline-hook replacement remains outside `bpftime`. Existing net-reduction and C ABI decisions still apply.
  - **Bounded diagnostics (`logger`, `print` / `bpf_trace_printk`) — required outcomes**: preloaded hot paths must remain silent by default: zero `stdout`/`stderr` writes, zero `printf`/`snprintf`/`spdlog` calls and zero disk files. Resource use must be bounded; explicitly enabled output must have a hard total size cap and fail open silently on `ENOSPC` or other errors. File I/O must stay outside injected hot paths. These requirements hold regardless of the sink design.
  - **Recommended logging design options, pending explicit maintainer selection**: a fixed-size lock-free SHM ring shared across forked processes is one option; overwriting oldest records with an atomic `dropped_count` is a proposed overflow policy. If selected, the ring would occupy preallocated space in the existing runtime SHM segment, within the existing two-shared-object limit, without creating a third SHM object. For explicitly enabled file output, rotating files (e.g. two files with a hard total cap) and repeated-error rate limiting/deduplication are recommended options. The quote requests a logger design; it does not select these mechanisms or make them mandatory. Implementation can proceed directly; merging a new mechanism still requires maintainer agreement.
  - **`LD_PRELOAD` safety redlines (seven pitfalls)**:
    1. **Fork safety**: no unbounded spinlocks or user-space mutexes on in-process hot paths; unavoidable cross-process locks use `EOWNERDEAD`-recovering robust mutexes with bounded non-blocking acquisition. Detect PID changes across `fork()`.
    2. **Async-signal safety and TLS**: static `initial-exec` TLS nested reentrancy/suppression guards; never a process-wide temporary suppression flag, dynamic TLS or hot-path heap allocation.
    3. **Host `errno`**: zero hot-path clobbering; any already-approved syscall uses a raw syscall rather than a libc wrapper mutating TLS `errno`. Existing syscall exemptions and the ban on host-`errno` save/restore wrappers remain unchanged.
    4. **FD hygiene**: `O_CLOEXEC`, close the SHM fd immediately after `mmap`, avoid low FDs and fail open if the host closes descriptors.
    5. **Exit safety**: atomic quiescing; no `atexit` heap teardown or unmapping active trampolines/SHM.
    6. **SHM bounds**: bounded `/dev/shm` footprint with safe orphan cleanup; no dynamic SHM growth on hot paths.
    7. **Stack, symbols and ABI**: small hot-path stack frames (below 1–2 KiB), hidden visibility plus a version script, `MSG_NOSIGNAL`, and red-zone/ABI register preservation.
  - **Compiler-native enforcement, no extra custom scanners**: `#![no_std]` without `alloc` or allocator FFI keeps heap allocation unavailable; `#![forbid(unsafe_code)]` on algorithm/business modules enforces safe Rust, isolating unavoidable FFI/SHM view primitives in minimal modules. Retain the existing `#[panic_handler]` undefined link sentinel to reject reachable panic/abort paths. Omit `extern "C"` declarations for `printf`/`malloc`/`atexit` so accidental undeclared calls fail compilation. Use native `-fvisibility=hidden` / `--version-script`, static `initial-exec` TLS and compiler stack-frame warning flags where applicable.
  - **Merge gate**: CI must genuinely pass; fix failures rather than bypassing them. Independent review / patrol must sign off on the exact HEAD with zero blockers, and every design redline must hold.

- **2026-12-20: move the last stray component headers, syscall-id generator and five component tests out of `runtime/`**

  > 该迁出去的还有剩下吗
  > 立刻马上删掉 cpp runtime里面的东西
  > 必须每一个都是净减少
  > 不要新增任何抽象层和包装

  - **Headers follow their consumers**: `bpftime_agent_ipc.hpp` moves to `agent/`, `bpftime_gpu_hooks.hpp` to `attach/nv_attach_impl/include/` (include path only, so the CPU-only runtime still resolves the weak GPU hook declarations without linking the CUDA backend), the Darwin-only `bpftime_epoll.h` to `syscall-server/`, and the BPF-side `bpftime_usdt_compat.bpf.h` to `example/minimal/usdt_minimal/`; bare-name includes and existing component include directories are unchanged.
  - **One syscall-id generator instead of two**: the legacy five-line `runtime/generate_syscall_id_table.sh` is deleted along with the runtime-level `syscall_id_table` target. The robust attach-side script moves to `cmake/generate_syscall_id_table.sh` and now produces the same `name number` table for both `syscall-server/syscall_server_utils.cpp` and `attach/syscall_trace_attach_impl/src/syscall_table.cpp`; each component keeps its own generated header and target.
  - **Moved tests join existing component executables**: process-filter cases join `bpftime_agent_tests`, attach-failure cases join `bpftime_frida_uprobe_attach_tests`, synthetic-kallsyms and system-analysis pt-regs cases join `bpftime_syscall_server_tests`, and software-perf-event cases are compiled into `bpftime_syscall_server_tests`, whose link closure already covers the perf backend and VM registration. The pthread-key helper stays at `agent/test/assets/` beside its consumer after #1479. The obsolete syscall-server translation units, frida/trap link blocks and perf-event link entry leave the runtime test target with its own closure. No CMake option, environment variable, wrapper or abstraction is added, and `robust_shm_mutex.hpp` is untouched.

- **2026-12-20: separate Rust runtime structures and centralize the C ABI**.

  > rust 的数据结构不要混在一起，你看看 runtime 目录怎么设计符合良好的工程习惯，代码量最小
  >
  > runtime/build.rs 目前只扫了一层 src/*.rs。对外暴露只能暴露高层次的 api，包括控制的 bpf call，以及允许动态注册 map / helper 的机制。map 细节没必要暴露，你觉得呢
  >
  > 对的。

  - `runtime/src/` uses `shm/`, `map/` (`array`, `hash`, `lpm_trie`, `queue`, `bloom_filter`, `stack_trace`, `ringbuf`, `perf`), and `prog/`; new structures go in their family module.
  - Those modules stay `pub(crate)` and contain no exported C functions. `ffi.rs` owns every C export; `ffi.rs` also owns the three C descriptor layouts; `build.rs` reads only that boundary.
  - Existing symbols remain through thin shims until high-level control/BPF-call APIs and dynamic map-ops/helper registration replace them.

- **2026-12-20: delete the `platform_utils.cpp` C++ shell and move CPU/vCPU leasing into the no_std Rust runtime** (follow-up to #1461).

  > 立刻马上删掉 cpp runtime里面的东西
  > 不要在 cpp 上面来费时间
  > 上层 C++ 壳子 必须删掉. runtime 对外暴露的只能有 C 或者 rust 接口.
  > 每一个 rust 重写都必须净减少。header 是不是可自动生成，不算进去。

  - The per-thread CPU/vCPU lease state machine, perf-output CPU selection and async-slot accounting move into `runtime/src/prog/platform.rs`; C++ keeps only generated ABI declarations, the Darwin `cpu_set_t` shim, two RAII guards and the stateless tracepoint-id hash, plus small adapters to the existing shared-memory vCPU mutex and async ring. Deleting the `.cpp` and shrinking the header keeps the slice strictly net-negative.

- **2026-12-20: move the handler-manager slot table and lookup/alloc/free bookkeeping into the `no_std` Rust crate and delete the C++ `handler_manager.cpp` shell**

  > 立刻马上删掉 cpp runtime里面的东西
  >
  > 不要在 cpp 上面来费时间
  >
  > 上层 C++ 壳子 必须删掉. runtime 对外暴露的只能有 C 或者 rust 接口.
  >
  > 每一个 rust 重写都必须净减少。header 是不是可自动生成，不算进去。

  - **C++ shell deleted, Rust owns the slot table**: `runtime/src/handler/handler_manager.cpp` (the standalone translation unit holding `find_minimal_unused_idx`, the occupancy branch of `set_handler`, `is_allocated`, `clear_id_at`'s bookkeeping and `clear_all`) is removed from `runtime/CMakeLists.txt` and the tree. Its slot find/is-allocated/claim/clear logic moves into a new `#![no_std]`, no-`alloc`, zero-dependency `runtime/src/handler_manager.rs` (66 lines) exposing five `extern "C"` functions over one preallocated flat byte region. The C++ header keeps the variant payload vector, the long-name spill pool (its `__atomic` 0/1/2 contract and comments are unchanged) and inline lifecycle methods that call the Rust ABI.
  - **Build-generated C header, nothing checked in**: `runtime/build.rs` already scans `#[no_mangle] pub extern "C" fn` signatures; the five new prototypes are emitted into `${CMAKE_CURRENT_BINARY_DIR}/generated/bpftime_runtime_rs.h` automatically, so no hand-written ABI header is added to git and it cannot drift.
  - **Native no_std/panic gates, no scanner**: the module uses only `core::sync::atomic`, rejects every out-of-range fd with a Linux `errno`, and never indexes or unwraps on the shared-memory region, so no path can panic; the existing `panic = "abort"` profile plus the crate `#[panic_handler]` keep the link-time zero-panic guard and no `std`/`alloc`/external crate enters the static archive (verified offline on `x86_64` and `aarch64-unknown-linux-gnu`).
  - **Relocatable shared-memory layout and ABI guard**: the Rust region is referenced only through a boost `offset_ptr<uint8_t>` allocated from the segment manager (no raw pointer in shared memory); `shm_abi_version` gains one extra marker so a segment written by the previous layout fails `abi_valid()` and fails open instead of being reinterpreted. The architecture-neutral 6144-slot/2 MiB footprint `static_assert` and every existing invariant/ABI comment are retained.
- **2026-12-20: delete the remaining queue, stack, bloom-filter and stack-trace C++ map shells**.
  > 上层 C++ 壳子 必须删掉. runtime 对外暴露的只能有 C 或者 rust 接口.

- **2026-12-20: delete implementations replaced by Rust; each rewrite must reduce code** (#1462).

  > 把 cpp 都删掉
  > 重写了也得删掉
  > 每一个 rust 重写都必须净减少。header 是不是可自动生成，不算进去。

- **2026-12-20: never ask or block on pre-implementation approval; start work directly, keep the Frida replacement outside `bpftime`, and delete replaced C++ in Rust runtime rewrites** (#1419, #1461).

  > 不要放在 bpftime 里面
  >
  > 别问我
  >
  > 禁止问我，说了必须开工，改掉错误的decisition，这不是我的原话
  >
  > 把 cpp 都删掉
  > 重写了也得删掉
  >
  > 新机制合并还是要同意

  - **Start work directly; merge-time agreement for new mechanisms**: corrects and supersedes the erroneous 2026-11-26 entry (whose numbered "new mechanisms are agreed on first / >100 lines" quote was not the maintainer's verbatim words) and the residual pre-implementation gate in 2026-11-28. Never ask or block before starting work — implement and open pull requests directly; merging a new mechanism still requires maintainer agreement.
  - **Frida replacement lives outside `bpftime` (#1419)**: the minimal, zero-dependency inline binary instrumentation library replacing `frida-gum` is developed in a separate repository outside `bpftime`, not added inside `bpftime`.
  - **Delete replaced C++ in Rust runtime rewrites**: every Rust rewrite slice under `runtime/` must delete the replaced C++ implementation instead of keeping parallel C++ and Rust implementations side-by-side, so every slice achieves net line reduction.

- **2026-12-19: every Rust runtime rewrite is a strict net-negative slice, the C header is build-generated, and symbol scripts are replaced by native compiler flags** (#1461).

  > rust 重写也不应该膨胀吧
  >
  > runtime/check_symbols.py？？？？不应该用编译 flag？删掉类似的脚本。
  >
  > 每一个 rust 重写都必须净减少。header 是不是可自动生成，不算进去。

  - **Strict net-negative slice**: the five fixed-slot userspace array maps (`ARRAY`, `PERCPU_ARRAY`, `PROG_ARRAY`, `PERF_EVENT_ARRAY`, `ARRAY_OF_MAPS`) collapse onto one `#![no_std]`, no-`alloc` Rust module behind the existing unified `array_map_impl`; the standalone `flat_array_table.hpp` is deleted and the C++ facade only keeps kind dispatch, prog-fd encoding and the kernel syscall path, so total changed lines are strictly net-negative with every safety and UAPI-errno comment retained.
  - **Header generated at build time, never checked in**: `runtime/build.rs` scans the `#[no_mangle] pub extern "C" fn` signatures with offline `std` only and writes `bpftime_runtime_rs.h` into the CMake build directory (`$BPFTIME_RS_HEADER_OUT`), so the ABI header is always in sync with the Rust signatures and adds zero hand-written header files to git.
  - **Compiler flags replace symbol scripts**: `#![no_std]`, no `extern crate alloc`, `panic = "abort"` in both Cargo profiles and the crate `#[panic_handler]` natively forbid panics, unwinding and heap allocation; no Python symbol-checking script is added, and later Rust slices follow the same compiler-native gate.

- **2026-12-19: delete the Python `nm` symbol-gate scanner and narrow mechanical build-time enforcement of the core-object redline to native compiler flags (an explicit, non-equivalent contract)**

  > runtime/check_symbols.py？？？？不应该用编译 flag？删掉类似的脚本。

  - **What is removed**: the only symbol scanner present in the tree, `cmake/check_symbol_gate.py` (an `nm -u` post-link scan over built ELF objects) and its root `bpftime_symbol_gate` CMake custom target, are deleted; no replacement symbol-scraping script is added. The gate was guarded by `CMAKE_SYSTEM_NAME STREQUAL "Linux"`, so it only ever ran on ELF and never covered macOS/Mach-O builds.
  - **Narrowed mechanical contract, not coverage-equivalent**: native flags now enforce only the exception-syntax part of the redline. `-fno-exceptions` makes `throw`/`try`/`catch` a hard compile error on the five flagged core objects (so `__cxa_throw` cannot be emitted), extending the existing per-translation-unit property already used in `runtime/`, `syscall-server/`, and `perf_event_attach_impl/` (#1315) to the two frida objects `frida_attach_entry.cpp` and `frida_register_conversion.cpp`; spdlog already builds with `SPDLOG_NO_EXCEPTIONS`. Clang's `-Werror=exit-time-destructors` additionally rejects static destructors that emit `__cxa_atexit`, but that diagnostic is Clang-only and is not enforced when building with GCC.
  - **Symbols no longer gated by any compiler flag**: `-fno-exceptions` does not reject direct `malloc`/`calloc`/`realloc`/`free`, allocation through `new` (`_Znwm`/`_Znam`), `abort`, or `__assert_fail`, all of which the deleted `nm` scanner did check. Per the maintainer's directive these stay enforced only as the documented code-review redlines (#1280, #1281, #1282 and `runtime/AGENTS.md`), not by a build-time mechanism; this is an explicit narrowing of the contract, not a like-for-like replacement.
  - **`platform_utils.cpp` loses its scan and cannot take the flag yet**: it includes `bpftime_shm_internal.hpp`, whose Boost.Interprocess headers carry unconditional inline `try/catch` that GCC and Clang reject under `-fno-exceptions`, so it keeps default exception handling until the tracked Boost.Interprocess removal (#1280) breaks that include chain, after which adding it to the per-translation-unit source list is a one-line change. All its functions are already `noexcept`, so object behavior is unchanged, and the deferral is intentional rather than an oversight.
  - **Native allocator enforcement and scope**: the pure-Rust `runtime/` crate introduced by #1461 is the first slice; as the rest of `runtime/` migrates into that crate, allocation and abort become compiler-unrepresentable through `#![no_std]` with no `extern crate alloc` plus `panic = "abort"` (already active in its Cargo profiles). Until the remaining C++ objects complete that migration, their allocator/abort discipline remains a review-only rule. This entry changes build flags and documentation only — no production source, CMake option, or CI workflow is added.

- **2026-12-19: move `runtime/fuzz/` into the existing `tools/fuzz/` directory so `runtime/` stays a pure Rust crate** (reuses an existing top-level directory; no new top-level entry is introduced, per the 2026-12-15 directory-layout rule (#1233)).

  > 合并去重为单个 runtime/core_rs/ 静态库 以后 runtime 应该是纯 rust 实现。fuzz 也移动出来。不需要 core rs，runtime 就是一个 rust crate

  - **Move, not rewrite**: The original move from `runtime/fuzz` to `tools/fuzz` preserved the harness, sanitizer flags and fixed-input replay. The replay now builds `../../tools/fuzz/map_ops_fuzzer.c` from `syscall-server/test/`.
  - **CMake boundary**: `tools/CMakeLists.txt` descends into `tools/fuzz/` only under `BPFTIME_ENABLE_FUZZING`; the root and `runtime/CMakeLists.txt` no longer reference a fuzz subdirectory. Because `BPFTIME_RUNTIME_INCLUDE` is scoped to `runtime/CMakeLists.txt`, the moved target includes `${CMAKE_SOURCE_DIR}/runtime/include` and `${CMAKE_SOURCE_DIR}/runtime/src` directly.
  - **Existing directory, no layout exception**: the harness moves into the existing `tools/` tree instead of creating a top-level `fuzz/` directory, staying within #1233; the top-level `README.md` is untouched. Builds without `BPFTIME_ENABLE_FUZZING` never configure the directory, so default build behavior is unchanged.

- **2026-12-19: replace shared-memory Boost handler strings with fixed inline `char[N]` plus one bounded long-name spill pool** (#1403).

  > 按这个看看要不要重做或者新的 PR? 总之替换掉 boost, 不要复杂的数据结构

  - **Flat fixed layout, no custom container**: every handler name is an inline fixed `char[N]` in the existing shared-memory structs (map/program 40, uprobe module 160, kprobe function and attach argument 128 bytes). No `std::string`, Boost string, pointer, or allocator remains in a name field. The per-slot size follows target alignment (216 bytes on x86_64, 224 on arm64); an architecture-neutral `static_assert(sizeof(handler_variant) * DEFAULT_MAX_FD_COUNT <= 2 MiB)` keeps the default 6144-slot table inside the smallest 2 MiB segment on every target.
  - **Bounded spill pool and lock-free reuse contract**: names from 128 to 2047 bytes use one preallocated flat array of 32 cells of 2048 bytes in the handler manager, referenced only by an integer `long_name_idx`; no pointer, heap container, lock, or syscall. Each cell has one `uint32_t` state accessed only through the portable `__atomic` builtins, one identical contract for writers and readers (a compare-and-swap with acquire-release on winning the claim and relaxed order on contention, release stores, and an acquire load, so the same code builds with both GCC and libc++): `0` free, `1` claimed, `2` ready. A writer claims a free cell with that compare-and-swap, fills it, then publishes `2` with release; readers acquire-load and accept only `2`, so a partial write is never observed. A writer killed while filling leaves the cell at `1`, costing one cell rather than serving stale contents. The owning handler returns the cell to `0` on destruction and the cell is claimable again; each successful store pairs with exactly one release. A name past its inline capacity or the 2048-byte cell returns `-ENAMETOOLONG` at the handler creation path instead of being truncated, with no partial handler or claimed cell left behind.

- **2026-12-19: move the libbpf-calling kernel-user shared maps out of `runtime/` into a dedicated `attach/kernel_user_map_impl/` library** (#1459).

  > 直接调用 libbpf 的内核-用户态共享映射 这个也可以移动出去到 attach 里面，专门一个 lib？这样可以确保 runtime 不需要链接链接libbpf

  - **Link boundary, no new CMake option**: the generic kernel-user map and the shared perf event array (plus the local fd-table helper) and the `bpf_prog_test_run`/BTF libbpf calls leave `runtime/` for a standalone `attach/kernel_user_map_impl/` static library that has zero Frida/Capstone dependency and is the only component linking `libbpf`/`elf`/`z`. `runtime/CMakeLists.txt` no longer links `bpf`/`libbpf` or adds libbpf include directories, and no build option, flag or environment variable is introduced; the library is added only under the existing `UNIX AND NOT APPLE AND BPFTIME_BUILD_WITH_LIBBPF` gate. This builds on the #1437 unification rather than reversing it: the single generic `kernel_user_map_impl` moves as-is.
  - **Direct weak linking, no registry or initializer call**: the runtime declares the `bpftime_kernel_user_*` and `bpftime_kernel_*` entry points in `bpftime_shm.hpp` and defines each as a one-line `__attribute__((weak))` fallback that returns `-EOPNOTSUPP`, `nullptr` or `false`, so `libruntime.a` resolves on its own with zero libbpf symbols. The attach library supplies the matching strong definitions and wraps its archive with `--whole-archive`, guaranteeing the strong objects are present and win the link over the weak fallbacks whenever a process (agent, syscall server, or a libbpf-enabled test) links the library. There is no registration table, no callback struct, no `initialize()` call and no constructor: linking the library is the whole wiring. A libbpf-free or macOS build keeps only the fallbacks and rejects the map family with the existing error behavior.
  - **Behavior preserved, no handler internals cross the boundary**: the shared-memory storage, the process-local fd/ringbuf slot tables and the perf-event transporter program move unchanged as pure renames. `map_init()` constructs the concrete implementation through the weak allocator and publishes the raw pointer itself; element operations and teardown pass that pointer and the map type straight to the strong functions, which call the typed implementation directly. The runtime never names the concrete libbpf-backed type, and the pre-existing third-party `bpftime_register_map_ops` table stays solely for opted-in external maps exactly as on master.
  - **RISC-V link context — define the `btf__parse_raw` test wrapper on every Linux architecture so the RISC-V link resolves** (technical context for this relocation, not a separate decision):
    - **One linker option, one matching wrapper definition on every Linux arch**: `runtime/unit-test/CMakeLists.txt` passes `-Wl,--wrap=btf__parse_raw` to `bpftime_runtime_tests` on all Linux architectures because the moved `kernel_user_map_impl` object calls `btf__parse_raw` on every arch. The wrapper in `test_probe.cpp` was compiled only under `__x86_64__`/`__aarch64__`, so on riscv64 the wrap reference had no definition and the final link failed. The fix widens the wrapper guard from the x86/arm arch list to `defined(__linux__) && BPFTIME_BUILD_WITH_LIBBPF`, keeping the seam definition in the same binary the all-Linux seam option is applied to, with no CMake link-flag change and no new option.
    - **Test-only seam, production untouched**: the wrapper still just delegates to `__real_btf__parse_raw` unless a test sets `task_test_no_btf`; that flag is set only by the x86_64/aarch64 task-layout tests, which stay under their original arch guard. On riscv64 the wrapper is a pure pass-through, so runtime behavior is unchanged while the symbol resolves. The libbpf headers move onto the same Linux+libbpf guard; `malloc.h` stays x86/arm-only because only those tests call `malloc_usable_size`.
    - **Verified with the real cross toolchain, not inferred**: a riscv64 cross compile of the actual `test_probe.cpp` emits a RISC-V object with a defined `T __wrap_btf__parse_raw`, and a minimal `ld --wrap` link reproduces the exact `undefined reference to '__wrap_btf__parse_raw'` without the wrapper and links cleanly with it. The native libbpf-ON `bpftime_runtime_tests` and the libbpf-OFF `runtime` build both stay green.
  - **Kernel-user dispatch is a direct built-in switch case, not the external-map table**: `map_init()` handles the four `BPF_MAP_TYPE_KERNEL_USER_*` types in explicit switch cases that call the weak allocator, restoring the master shape where they were built-ins rather than third-party external maps. The `BPFTIME_ALLOW_EXTERNAL_MAPS` opt-in and `global_map_ops_table` therefore keep their master semantics for genuine third-party maps only. No environment variable, build flag, persistent state or extra abstraction is introduced, and the change stays on the cold map-creation/teardown path plus direct element dispatch.

- **2026-12-19: restore host `errno` once at the syscall-trace dispatch edge** (#1407; narrows the 2026-12-18 host-`errno` save/restore ban (#1355) below).

  > 我就是maintainer，你可以直接让我决定

  - **Maintainer's choice**: selected the option "Restore once at the edge (Recommended)" when asked how to fix syscall trace leaking `errno` from BPF helpers into the host after #1363.
  - **One exception, one place**: `syscall_trace_attach_impl::dispatch_syscall()` reads `errno` once, after deciding that callbacks will run, and writes it back on each return that follows the callbacks. The no-callback fast path is unchanged. Everything else in `runtime/` and `attach/` keeps the #1355 ban: no other save/restore guard, and helpers still return negative error codes without writing `errno` themselves.
  - **Why this edge needs it**: helpers reach libc wrappers that write the thread's `errno` (for example `syscall(SYS_process_vm_readv, ...)` in `bpf_probe_read*`, which sets `EFAULT` on a bad pointer), and a successful host syscall never rewrites `errno`, so the host would see the helper's value. Frida/Gum already preserves the system error around its listeners, and the trap backend admits no helper that touches `errno`, so neither needs a restore.

- **2026-12-19: move the software perf-event sampler out of `syscall-server/` into the Frida/Capstone-free `attach/perf_event_attach_impl/` backend** (#1396).

  > 1396 是不是放在 attach 里面，包括 perf event 是不是也要在 attch 你们单独一个文件夹但是链接到 syscall server
  >
  > 我们要是讨论过的架构你还没做的得做掉，不允许排队或者拖延，通知所有人，现在就来 pr
  >
  > 代码量也要继续压缩

  - **Directory move, no new option or flag**: `syscall-server/perf_event_sampler.hpp` moves to `attach/perf_event_attach_impl/include/` as a header-only backend depending only on `runtime` / `base_attach_impl` plus POSIX/Linux headers, with no new CMake option and no Frida/Capstone link. `syscall-server` reaches it only through the `bpftime_perf_event_attach_impl` link target with bare-name includes, so the configure-time architecture guard stays green.
  - **Raw syscall primitive moves with it**: `seccomp_raw_syscall.{hpp,cpp}` becomes `raw_syscall.{hpp,cpp}` in the same backend as `bpftime::raw_syscall` (the `seccomp` nesting is dropped); the notifier, map_files resolver and runtime tests share the single definition, and standalone test harnesses keep their local seam. All sampling bounds, checks and behavior are preserved while boilerplate and comments are trimmed.

- **2026-12-19: unify the duplicated userspace array/hash map classes onto one generic implementation per family** (#1450).

  > 是不是现在 runtime 里面一个数据结构好多套实现。
  >
  > 所有都必须大砍，核心保持一套通用的。

  - **One generic implementation per userspace map family**: the nine per-variant files (`per_cpu_array_map`, `per_cpu_hash_map`, `perf_event_array_map`, `prog_array`, `map_in_maps`) fold into the existing `array_map_impl`, selected by an `array_map_kind` tag (plain / per-CPU / perf-event / prog-array / map-of-maps), and `basic_hash_map_impl<Lru>`, which gains a per-CPU constructor alongside its plain one. This continues the 2026-12-19 #1437 rule that every core data-structure family keeps one generic implementation and no parallel per-variant classes come back.
  - **Shared-memory ABI contract — matching server/agent builds and a fresh segment**: the per-map data buffers keep their exact byte layout — the same preallocated `bytes_vec` sizing, the same 8-byte-rounded per-CPU stride and vCPU slot count, and the same preallocated `hash_table` slot pool — so map contents are interpreted identically. What changes is the C++ wrapper object the segment manager allocates around each buffer, because the unified classes carry the kind / ncpu / slot-count fields, so a segment must be created and opened by matching syscall-server and agent builds; a process never reinterprets a segment written by an older build. On startup the syscall server removes a stale segment that has no alive agent (`SHM_REMOVE_AND_CREATE` removes it unconditionally), so an upgraded pair starts from a fresh segment. This is the same matching-build / fresh-segment boundary accepted for the #1272 layout change; no cross-version open-old-segment behavior is promised or added, and no open-time compatibility guard is enforced for it. Rollout ordering relative to the handler-name fingerprint in #1382 stays independent: this change keeps the existing handler name and the fresh-segment boundary, while #1382 separately versions that name, so either may land first without a process ever opening an older build's segment. The no_std Rust userspace array rewrite in #1461 replaces this single generic C++ array family instead of running alongside a second per-variant C++ array implementation, so the two efforts do not keep overlapping C++ replacements.
  - **No new mechanism**: no lock, lock callsite, heap container, SHM allocation class, CMake option, environment variable or syscall is added; `robust_shm_mutex.hpp` is untouched and every unified map keeps `should_lock = false` lock-free lookups. The plain `BPF_MAP_TYPE_ARRAY` lookup keeps its frame-free leaf fast path, and the rare fd-backed/per-CPU kinds move to a `noinline` slow path.

- **2026-12-19: decouple frida and the concrete VM backends from the core `runtime` link line** (#1422).

  > frida libbpf、ubpf、LLVM、CUDA 是不是都要从 runtime 解耦?
  >
  > 立刻解耦

  - **Link boundary only, no new mechanism**: `runtime` no longer links `libfrida-gum.a` or `bpftime_trap_uprobe_attach_impl`. The one trap integration point moves behind `base_attach_impl::runs_in_signal_context()`, and the signal-safe helper check reads the fixed trap helper ids, so the core names no concrete attach backend and sets no backend-availability macro.
  - **VM backends are chosen by assembly targets**: vm-core (`bpftime_vm`) links only the backend-agnostic `bpftime_vm_compat`; the agent, runtime tests and examples link the uBPF/LLVM archive they actually run.

- **2026-12-19: keep one generic kernel-user shared map implementation in `runtime/src/bpf_map/shared/` instead of per-variant classes** (#1437).

  > 是不是现在 runtime 里面一个数据结构好多套实现。
  >
  > 大幅度削减代码
  >
  > 所有都必须大砍，核心保持一套通用的。

  - **One generic implementation per core data structure family**: the three duplicated forwarding classes `array_map_kernel_user_impl`, `percpu_array_map_kernel_user_impl`, and `hash_map_kernel_user_impl` (six `.hpp`/`.cpp` files) fold into one `kernel_user_map_impl` in `runtime/src/bpf_map/shared/kernel_user_map.{hpp,cpp}`, selected at construction by `bpf_map_type`. Every core data structure family in `runtime/` keeps ONE generic implementation; no parallel duplicate per-variant map classes are added back.
  - **Behavior preserved, including the mmap fast path**: the exact `BPF_F_MMAPABLE` array stride `roundup(value_size, 8)` element addressing, mmap/fd `.bss` slot-table handling, per-cpu stride and possible-CPU sizing, and syscall forwarding for hash/per-cpu maps are unchanged. The lock-free user ring-buffer registry and transporter program in `perf_event_array_kernel_user.{hpp,cpp}` stay intact; both files are unchanged from `master` and carry no edits in this PR. Userspace maps, GPU maps and `ringbuf_map` are out of scope.
  - **Process-local handles stay out of shared memory**: the generic class keeps the same `process_local_slot_table` machinery (`kernel_user_map_local.hpp`); no OS fd or mmap pointer enters shared memory, and no host `errno` save/restore guard is introduced.

- **2026-12-18: remove `runtime/extension/`; the userspace XDP context header moves to `example/xdp-counter/`** (#1402).

  > 实验性质的 XDP 扩展放进 example.

  - **Directory removal, no new flags**: `runtime/extension/userspace_xdp.h` moves to `example/xdp-counter/userspace_xdp.h` with `git mv` rename history, and `runtime/extension/extension_helper.cpp` is deleted; `runtime/CMakeLists.txt` no longer compiles the extension translation unit, and no CMake option, environment variable, or configuration flag is added.
  - **Behavior preserved, XDP helpers stay in the runtime**: the two generic userspace function (ufunc) helpers (IDs 1000 and 1001, used by `example/hotpatch/redis`) keep the same indices, names, and function pointers; their static helper group is now defined directly in `bpftime_helper_group::get_ufunc_helper_group()` in `runtime/src/bpf_helper.cpp` instead of a separate extension translation unit. The XDP helpers `bpf_xdp_adjust_head` / `bpf_xdp_adjust_tail` / `bpf_xdp_load_bytes` stay in `runtime/src/bpf_helper.cpp`, and the userspace `xdp_md` layout becomes a file-local struct next to them, byte-identical to `example/xdp-counter/userspace_xdp.h`.
  - **Example ownership**: only the context header sits next to the userspace XDP example that documents the layout. No unbuilt copy of the ufunc helper group is kept, because the runtime still registers it (unlike the io_uring helpers moved in #1209, which the runtime no longer registers). After the change `runtime/` contains no `extension/` directory.

- **2026-12-19: move the `runtime/object/` ELF loader out of `runtime/`, not into a new top-level directory** (#1405).

  > runtime/object/ ELF 对象加载器（3 文件，285 行）... 这个也拆出去
  >
  > 这个不要 top level，你看看放在哪里合适。

  - **Extraction without a new top-level directory**: the three ELF loader files (`CMakeLists.txt`, `bpf_object.cpp`, `bpftime_object.hpp`) leave `runtime/` per the "拆出去" instruction, while the 2026-12-15 rule forbidding new top-level files and directories and the "这个不要 top level" instruction rule out a top-level destination. The precise parent was left to the implementer ("你看看放在哪里合适"); this PR places the loader at `tools/object/`, an existing top-level directory that already holds its userspace consumers (`bpftimetool`, the CLI, and the AOT tool).
  - **Wiring moves with it, no new flags**: `tools/CMakeLists.txt` adds `object/` under the existing `BPFTIME_BUILD_WITH_LIBBPF` gate before its other subdirectories and `runtime/CMakeLists.txt` no longer includes it; the relative build-interface include paths gain one depth level and resolve to the same absolute directories. The `bpftime-object` target name, its public include directory, and every consumer link line are unchanged, and no CMake option, environment variable, or flag is added.

- **2026-12-19: never delete or trim the full `enum bpf_func_id` table in `runtime/src/bpf_helper.cpp`** (#1238, #1244, #1404).

  > 不需要删掉 helper id 表格。你可以开一个 issue 追踪哪些值得实现，哪些无意义。
  >
  > — #1238, 2026-12-16 ([comment](https://github.com/eunomia-bpf/bpftime/pull/1238#issuecomment-7764915647))

  > 我是不是说过禁止删掉这个表格，comment 和 decisiton 都记录进去。
  >
  > — #1404, 2026-12-19 ([comment](https://github.com/eunomia-bpf/bpftime/pull/1404#issuecomment-7861685515))

  Keep the complete 212-entry Linux UAPI `enum bpf_func_id` table in `runtime/src/bpf_helper.cpp` intact rather than pruning it down to currently referenced helper IDs (helper implementation tracking lives in #1244). Preserve the inline comment directly above `enum bpf_func_id` stating that entries must not be deleted so future cleanup passes do not trim it again.

- **2026-12-18: move `/dev/null` handle fd reservation out of `runtime/` into `syscall-server/`** (#1391).

  > 要不要合并并且移动到 syscall server
  >
  > 立刻做

  - **Clean layer boundary and two handle fd hooks**: `runtime/` never opens an OS descriptor for BPF handles and keeps no per-slot registry. It exposes two plain function-pointer hooks, `set_handle_fd_reserve_hook()` and `set_handle_fd_release_hook()`, both null in standalone `libruntime` processes. Standalone calls with `fd == -1` reserve a pure shared-memory slot via `bpftime_shm::allocate_unused_slot()`, high end downward and never 0..2, without touching the OS descriptor table; standalone creation is single-threaded by contract.
  - **The syscall server owns every real reservation**: when a `syscall_context` is alive it installs both hooks at construction and detaches them in its destructor. The reserve hook is `syscall_context::reserve_handle_fd(min_fd)`, which opens a cloexec `/dev/null` descriptor through raw un-interposed syscalls (`orig_openat_fn`, `orig_syscall_fn`, `orig_close_fn`) and raises it to the reservation floor with `F_DUPFD_CLOEXEC`; the release hook is `orig_close_fn()`. Every handle created in the process — maps, programs, links, perf events and standalone/local epolls — therefore keeps a real open kernel descriptor on its slot number from creation until `bpftime_close()`. Because the slot number is occupied in the kernel fd table for the handle's whole lifetime, automatic descriptor allocation (`open(2)`/`openat(2)`, `socket(2)`, `pipe(2)`, `dup(2)`, `fcntl(F_DUPFD)`/`F_DUPFD_CLOEXEC`) can never return that number, so neither the host-closes-first nor the bpftime-closes-first collision can occur through automatic allocation, matching normal Linux BPF fd behavior. An explicit `dup2(2)`/`dup3(2)` replacement onto an already-open number, or a raw syscall that bypasses the syscall server, follows normal OS fd replacement semantics rather than adding an fd-tracking state machine. A slot another process still occupies in the shared handler table is skipped by raising the reservation floor and retrying.
  - **Single reservation entry point and simple close/dup paths**: all explicit syscall-server reservations go through `reserve_handle_fd()` and `with_reserved_fd()`, which closes the descriptor on any creation failure; a failed standalone allocation releases its slot through the same release hook. `handle_close()` calls `bpftime_close()` for owned slots (the release hook closes the backing descriptor) and only reaches `orig_close_fn()` for plain host descriptors. The fd-free bitset, its occupancy/claim/release hooks, the `dup3` `EBUSY` workaround and the `F_DUPFD` fd-free skip loop are all deleted; `handle_fcntl()` only emulates map dups and otherwise passes through, matching the pre-refactor reservation guarantee.
- **2026-12-19: move GPU-only maps and the CUDA attach context out of the runtime into the NVIDIA attach backend** (follow-up to #1357).

  > GPU 专属代码（最该拆，19 文件、约 3,000 行）... 立刻拆分, 之前不是说了怎么拆分吗? 放进 atatch 对应的

  - **Single-repository directory move, no new option**: the GPU-only translation units move by full `git mv` from `runtime/src/attach`, `runtime/src/bpf_map/gpu`, `runtime/src/bpf_map/gpu_kernel_shared`, and `runtime/unit-test/cuda` into `attach/nv_attach_impl/` (plus its `bpf_map/`, `gpu_kernel_shared/`, and `test/` subdirectories). After #1432 the four legacy GPU array map pairs land as the unified `nv_gpu_array_map.{hpp,cpp}`. No CMake option, environment variable, or configuration flag is added; `runtime` links `bpftime_nv_attach_impl` only under the pre-existing `BPFTIME_ENABLE_CUDA_ATTACH` gate, and CPU-only builds compile zero CUDA or GPU-map source.
  - **Direct weak linker hooks, no callback registry or wrapper layer**: the runtime no longer names any CUDA type and holds no GPU callback table, registry struct, or registration constructor. `attach/nv_attach_impl/include/bpftime_gpu_hooks.hpp` declares plain C-linkage hook functions (attach state, watcher, shared-memory device registration, ringbuf drain, and the seven GPU map lifecycle/elem operations over scalar and opaque-pointer arguments only). The runtime defines weak fallback symbols (null/no-op/`-EOPNOTSUPP`) so a CPU-only process links without the backend; `attach/nv_attach_impl` supplies the strong definitions, which the static linker selects because the backend is pulled in whole-archive under `BPFTIME_ENABLE_CUDA_ATTACH`. Weak definitions are honoured by both ELF and Mach-O. The seven GPU map types reach their implementation in `map_init()`/elem dispatch through a direct `is_gpu_map_type` switch to these hooks, independent of the third-party `BPFTIME_ALLOW_EXTERNAL_MAPS` opt-in, which still gates only `bpftime_register_map_ops` external extensions; per-thread value size reads the constructed count through `bpftime_gpu_map_thread_count`, falling back to the map attribute in CPU-only builds. The per-process mailbox, watcher thread, and device registration stay in the backend behind opaque `void *` state.
  - **ROCm path unchanged**: the ROCm attach backend is self-contained and never called the moved CUDA-only `create_map_basic_info`; it keeps populating its own CPU ARRAY/HASH `rocm_map_binding`, so the ROCm build loses no symbol.
  - **Behavior preserved, build wiring moved with the sources**: map implementations, shared-memory storage, the `robust_shm_mutex` locking taken through `with_robust_shm_lock`, and the GPU ringbuf thread-count clamp retry (still catching `boost::interprocess::bad_alloc`) are preserved. Under the #1303/#1315 `-fno-exceptions` rollout (tracked in #1315), exactly the seven Boost.Interprocess-dependent moved translation units listed in `NV_GPU_TUS` keep a per-source `-fexceptions` option because Boost 1.74 inline `interprocess_exception` constructors contain `try/catch` (eleven TUs carried the option before the #1432 array-map unification collapsed the four legacy array pairs into `nv_gpu_array_map.{hpp,cpp}`); the target-wide flag is unchanged and every other TU stays `-fno-exceptions`. The moved target keeps the same libbpf uapi include directories and `libbpf`/`elf`/`z` link libraries, and puts `vm/compat/include` first so its `ebpf_inst.h` shim (no `BPF_REG_*` enum) wins over `vm/llvm-jit/src/ebpf_inst.h`, matching the runtime include order.

- **2026-12-18: remove the `BPFTIME_ENABLE_MPK` write-window guard** (#1370).

  > https://github.com/eunomia-bpf/bpftime/pull/1370 确认一处

  Maintainer confirmed removal (typo for `确认移除`) after reviewing the threat model and cross-process crash-isolation boundaries. `BPFTIME_ENABLE_MPK` was x86_64-only, only guarded accidental in-process writes outside the write window rather than cross-process corruption, and paid out-of-line call overhead on every map/program call in default builds. Cross-process crash safety is pursued instead through pointer-free flat shared memory and OS page-table isolation.

- **2026-12-18: move `syscall-server/` out of `runtime/` to a top-level directory inside the same repository, with no new flags** (#1357).

  > 你觉得 bpftime 核心注入所有进程的 agent 是不是 c 写更好？另外，能不能把 syscall server 移动出来？
  >
  > 不需要拆分不同仓库
  >
  > 对, 都去做, gpu 放进 归入 attach/nv_attach_impl/ + attach/rocm_attach_impl/
  >
  > 你这个立刻开 PR, 之后可以 rebase
  >
  > 文档里面没开 PR 都立刻开
  >
  > 不需要新增 flag

  - **Single-repository top-level move**: `runtime/syscall-server/` moves to top-level `syscall-server/` (full `git mv` rename history) inside the same repository; no separate repository is created. The build target name `bpftime-syscall-server`, the output `libbpftime-syscall-server.so`, and the install destination stay byte-for-byte compatible — only the build-tree directory changes from `build/runtime/syscall-server/` to `build/syscall-server/`.
  - **No new flags or knobs**: the root `CMakeLists.txt` includes `add_subdirectory(syscall-server)` under the existing unconditional build flow (the previous `runtime/CMakeLists.txt` inclusion had no platform/option gate), and `runtime/CMakeLists.txt` no longer includes it. No CMake option, environment variable, or configuration flag is added, per "不需要新增 flag". Relative include paths and the existing architecture guard are adjusted for the new directory depth only.
  - **Boundary preserved, zero hot-path change**: the fake kernel still links the `runtime` target in one direction only; `runtime/src/`, `runtime/include/`, and `runtime/agent/` gain no back-references into `syscall-server/`, and no runtime/agent source or hot-path code changes — only build wiring, build-tree path strings (CLI, workflows, scripts, examples), and documentation paths.

- **2026-12-18: move `agent/` out of `runtime/` to a top-level directory inside the same repository, symmetric with top-level `syscall-server/`, with no new flags** (#1409).

  > runtime/agent/（1,253 行）：与顶层 syscall-server/ 对称升到顶层 agent/，这样 runtime/ 就只剩下两端共用的共享内存 + 纯用户态 map + helper + handler 极简底座。立刻做.

  - **Exception to the 2026-12-15 no-new-top-level-directories decision** ([#1233](https://github.com/eunomia-bpf/bpftime/pull/1233)): this move creates the top-level `agent/` directory, which that entry otherwise forbids. The maintainer's verbatim instruction quoted above directs exactly this relocation ("…与顶层 syscall-server/ 对称升到顶层 agent/…立刻做."), so it is a specific, maintainer-directed exception to the 2026-12-15 rule, on the same basis as the earlier top-level `syscall-server/` move (#1357). The general prohibition still stands for every other new top-level file or directory; this entry does not reverse it.
  - **Single-repository top-level move, exact `syscall-server/` convention**: `runtime/agent/` moves to top-level `agent/` via `git mv` (full rename history) inside the same repository, mirroring the earlier `runtime/syscall-server/` move. The build target name `bpftime-agent`, the output `libbpftime-agent.so`, the exported-symbol version script, and the `~/.bpftime` install destination stay byte-for-byte compatible — only the build-tree directory changes from `build/runtime/agent/` to `build/agent/`.
  - **No new flags or knobs**: the root `CMakeLists.txt` includes `add_subdirectory(agent)` under the existing unconditional build flow, and `runtime/CMakeLists.txt` no longer includes it. No CMake option, environment variable, or configuration flag is added. Relative include directories are adjusted for the new depth only (`../runtime/include`, `../third_party/`).
  - **Boundary preserved, zero hot-path change**: `agent/agent.cpp`, `process_filter.hpp`, and `agent.version` are byte-identical pure renames; the agent still links the `runtime` target in one direction and gains no new dependency. Only build wiring, build-tree path strings (CLI lookup, workflows, scripts, benchmark/example configs), workflow path filters (`agent/**` listed next to `syscall-server/**`), and documentation paths change; `runtime/` now holds only the shared-memory, userspace map, helper, and handler base used by both the agent and the syscall server.

- **2026-12-18: no new CI workflow files without maintainer approval; example checks stay in `test-examples.yml` and kernel compatibility tests stay in one workflow** (#1334).

  > 为啥不是放在 example 里面? 我没允许不要创新的 CI 文件. 内核相关的兼容测试也必须都在一个 CI 里面

  - **No new `.github/workflows/*.yml` files without maintainer approval.**
  - **Example verification lives in `.github/workflows/test-examples.yml`**: the `example/otel-ebpf-profiler` pinned-release verification runs as one job in this workflow.
  - **One workflow for kernel compatibility tests**: kernel compatibility tests run in one workflow.

- **2026-12-18: forbid saving and restoring host `errno` across `runtime/` and `attach/`** (#1355; supersedes the host-`errno` preservation bullet of the earlier 2026-12-18 `errno` entry below).

  > 保存恢复宿主 errno 也不允许搞
  >
  > 立刻做

  - **Zero host `errno` save/restore wrappers**: Do not add or keep `saved_errno`, `errno_guard`, `host_errno_guard`, or RAII wrappers that save `errno` on entry and write `errno = saved` on exit in `runtime/` or `attach/` (including `agent/`, `bpf_helper.cpp`, `syscall-server/`, and attach trampolines). Existing save/restore guards and tests asserting host `errno` preservation are removed rather than maintained.
  - **Existing `errno` write rules unchanged**: Internal implementations in `runtime/src/` and `attach/` still must not write `errno = ...` (return explicit negative error codes directly); only the outermost `runtime/syscall-server/` POSIX emulation edge converts internal negative return codes to `errno = -rc; return -1`, without adding `saved_errno` save/restore guards. `runtime/include/robust_shm_mutex.hpp` retains its separate explicit-approval gate (#1274).

- **2026-12-18: pin `example/otel-ebpf-profiler` to official release tag `v0.0.202632` instead of tracking rolling upstream `main`** (#1326; CI workflow split into #1334).

  > 能不能指定 release 版本，不要追
  >
  > 嗯，example。去锁定，并且example 里面要加入 ci 确保能 work，example 的文档也要按照对外标准写好

  - `example/otel-ebpf-profiler` pins upstream `open-telemetry/opentelemetry-ebpf-profiler` to official release tag `v0.0.202632` (`af6a487f9f0f`), avoiding rolling `main` ABI and config churn.
  - `example/otel-ebpf-profiler/scripts/run.sh --mode all` runs the unmodified pinned collector end-to-end as an unprivileged user across both uprobe mode (`probe_links`) and default out-of-process On-CPU sampling (C and Python targets without `LD_PRELOAD` on the targets); the GitHub Actions gate (`.github/workflows/test-examples.yml`) is added in #1334. Upgrades move deliberately between official release tags.


- **2026-12-18: enforce `runtime/` `std::` safety via compiler flags (`-fno-exceptions`) tracked in #1315 while preferring zero-overhead `std::` views over raw pointers** (#1303, tracking #1315; clarifies the 2026-12-18 runtime redlines `#1280`/`#1281` below).

  > 标准库是不是可以白名单啥的？
  >
  > 避免裸指针
  >
  > 去
  >
  > https://github.com/eunomia-bpf/bpftime/pull/1303 我觉得这样不如通过编译器参数控制
  >
  > 改文档并且把编译器track 的issue 开起来，然后你现在就去一个个修一个个做

  - **Compiler-flag enforcement (to be rolled out under #1315 / #1316)**: Rather than relying solely on a manual prose allowlist, enforce the zero-exception redline in CMake with `-fno-exceptions` (and `SPDLOG_NO_EXCEPTIONS`), fixing remaining translation units step by step. Any additional opt-in per-object symbol checks for hot-path `runtime/` objects are tracked separately as proposals in #1315 so setup-only GPU attachers and flag-gated background threads are unaffected.
  - **Zero-overhead `std::` views preferred over raw pointers**: Non-allocating, trivially destructible `std::` value/view primitives are allowed in `runtime/` and preferred over raw C arrays and raw `(ptr, len)` pointer pairs — notably `std::array<T, N>`, `std::span<T>`, `std::string_view`, lock-free `std::atomic<T>`, trivial `std::optional<T>` / `std::variant<...>` / `std::pair` / `std::tuple`, `<charconv>`, `<type_traits>`, `<bit>`, and non-allocating `<algorithm>`. Avoid throwing/aborting accessors (`.at()`, `.value()`, throwing `std::get`): under `-fno-exceptions`, `.at()` still calls libstdc++ `std::__throw_*` and `.value()`/`std::get` abort; use explicit bounds checks with `[]`, `has_value()`/`*opt`, and `std::get_if`.
  - **Existing decisions unchanged**: The 2026-12-18 runtime redlines (`#1280`/`#1281`/`#1282`, including zero heap `std::` containers and zero global static heap containers in `runtime/`) and the 2026-11-26 compile-flag background-thread decision stay exactly as written; this entry adds no new prohibitions.

- **2026-12-18: unify `QUEUE` and `STACK` maps onto one preallocated circular buffer guarded by an internal `robust_shm_recovering_mutex` (`should_lock = false`)** (replaces closed #1214; executes the 2026-12-18 lock-poisoning ban and runtime redlines above).

  > 1214 关闭
  >
  > 代码量能不能净讲少不少

  - Unifies `queue_map_impl` and `stack_map_impl` into a single header-only preallocated circular buffer (`queue_stack_map_impl<bool IsStack>`) with an internal self-healing `robust_shm_recovering_mutex` (L1, via `with_robust_shm_lock`), removing `queue.cpp`, `stack.cpp`, constructor `throw std::invalid_argument`, dynamic `vector::erase`/`insert`, and delegation to `bpf_map_handler::map_lock`.
  - `dup()`ed descriptors referencing the same `map_impl_ptr` share the internal recovering mutex automatically with zero changes to `bpf_map_handler` lock allocation and zero lock poisoning.

- **2026-12-18: move loader-only `epoll` state completely out of `bpftime_shm` and `runtime/` into a flat fixed-size `syscall-server` table, drop `memfd_handler`, inline `ringbuf` in `ringbuf_map_impl`, and drop `managed_shared_ptr`/`managed_weak_ptr` from SHM** (#1280, #1283, #1285).

  > 把 epoll 本地状态彻底搬出 bpftime_shm，runtime 必须极小。
  >
  > 立刻去做, 代码都要净减少. 之前旧的几个 PR 能不能也迁移过来?

  - Context: removes `epoll_handler` and `memfd_handler` from `handler_variant` and deletes all `epoll` state, declarations, and implementation from `bpftime_shm` and `libruntime` (`libbpftime-agent.so` links zero `epoll` code or `.bss`). Emulated `epoll` descriptors live strictly in `runtime/syscall-server/local_epoll.{hpp,cpp}` as a trivially destructible flat fixed-size `.bss` table (`64` instances / `1024` entries, `~24 KiB` zero-init `.bss`, zero `std::` containers, zero runtime heap allocation/deallocation, zero new locks, zero exceptions). Returns the native kernel `memfd` directly on Linux (`ENOSYS` on non-Linux), inlines `ringbuf` inside `ringbuf_map_impl`, and replaces `software_perf_event_shared_ptr` with `managed_unique_ptr`, changing `handler_variant` / `ringbuf_map_impl` SHM layout (requires matching server and agent builds) while cutting net LOC.


- **2026-12-18: forbid mutating `errno` inside `runtime/src/` and `attach/` internals; preserve host `errno` at injection boundaries and set `errno` only at the outermost `syscall-server` POSIX emulation boundary** (extends the 2026-12-18 runtime redlines `#1281`) (DEPRECATED in part — superseded by the 2026-12-18 host-`errno` save/restore ban (#1355) above: saving and restoring host `errno` at injection boundaries is now forbidden; zero internal `errno` writes, the outermost `syscall-server` boundary rule, and the `robust_shm_mutex.hpp` gate remain in force).

  > 能不能也禁止更改 errno？
  >
  > 对，立刻写进去

  - **Zero internal `errno` writes**: Internal implementations in `runtime/src/` and `attach/` (BPF maps, handlers, shared-memory layers, helpers, attach backends) must not write `errno = ...` as an out-of-band error channel; return explicit negative error codes (`-EINVAL`, `-ENOENT`, `-EEXIST`, `-EBUSY`, `-ENOMEM`, etc.) directly or via explicit error out-parameters instead.
  - **Transparent host `errno` preservation at injection boundaries**: Because underlying libc or kernel syscalls (such as `dlsym`, `clock_gettime`, `process_vm_readv`, or `futex`) can still overwrite `errno`, outermost host-injection entry points (`agent/`, attach trampolines, and `LD_PRELOAD` shims) save `errno` on entry and restore it on exit so host application threads never observe any `errno` change. Scattered inner `saved_errno` guards are removed as internal `errno` writes are eliminated.
  - **Sole allowed `errno` setter (`syscall-server` POSIX emulation edge)**: `runtime/syscall-server/` emulates Linux syscalls for BPF loaders (such as `libbpf`), where POSIX requires returning `-1` with `errno` set on error; only the outermost syscall-emulation wrapper boundary converts internal negative return codes to `errno = -rc; return -1`.
  - **Approval-gated file boundary**: `runtime/include/robust_shm_mutex.hpp` retains its separate explicit-approval gate from the 2026-12-17 `#1274` entry; its existing `errno` writes remain untouched until explicitly approved for modification.

- **2026-12-18: runtime core redlines — zero C++ exceptions (`-fno-exceptions`), zero `std::` containers / runtime alloc-free / Boost dynamic containers, minimal lock-free or self-healing concurrency, zero lock poisoning, minimal runtime code, and replace `boost::interprocess` ASAP** (#1280, #1281, #1282, #1283).

  > 编译与错误处理：全 runtime 零异常、零 try/catch（-fno-exceptions），全走错误码。
  > 数据布局与内存：全定长扁平数组 + 启动/建表一次性预映射，运行期零动态分配、零回收、零 Boost 动态容器、零全局静态堆容器。不能任何 std 的数据结构, 在 runtime 里面, 也不能 execpetion, 也不能 lock, 也不能 poison 或者任何分配回收内存
  > 并发：能进程/线程本地化或原子无锁解决的绝不加锁；仅剩极少数必须跨进程互斥的写入点使用短临界区、有界非阻塞、可自愈的健壮锁，彻底告别锁毒化。 runtime 代码尽可能少. 这几条, 写进 decesion, 确保修, 所有 PR 都扫描和修, 替换掉 boost尽快做
  >
  > 立刻通知别的, 立刻清理掉, 不要异常, 全部换成返回值

  - **Compile & error handling (`#1281`)**: Zero C++ exceptions (`throw`, `<stdexcept>`, `try/catch`) across `runtime/` and `attach/`; return explicit error codes/statuses (`-EINVAL`, `-ENOMEM`, `-EPERM`, `-EBUSY`, `-ENOTSUP`, `nullptr`), replace bare `std::get` with `std::get_if`, and target `-fno-exceptions`. Temporary narrow `catch (...)` boundaries are permitted solely around legacy third-party Boost allocation calls (with zero allocations or throwing logs inside `catch`) until `boost::interprocess` is removed.
  - **Data layout & memory (`#1280`)**: Preallocated flat fixed-size arrays mapped once at startup/map creation; zero runtime dynamic allocation or deallocation, zero global `static` heap containers (`__cxa_atexit`), zero `std::` container data structures (`std::unordered_map`, `std::map`, `std::set`, `std::list`, `std::deque`, `std::vector`, heap `std::string`, `std::shared_ptr`) in `runtime/`, and actively replace `boost::interprocess` dynamic containers and `managed_shared_memory` with flat shared-memory mappings ASAP.
  - **Concurrency & size discipline (`#1282`, `#1283`)**: Prefer process/thread-local flat storage and lock-free atomics; never add ad-hoc `std::mutex` in `runtime/`; only the minimal unavoidable cross-process write sites may use short, bounded non-blocking, self-healing `robust_shm_recovering_mutex`; lock poisoning is completely forbidden (entry below). Keep `runtime/` code as small and general as possible, and keep cleanup/simplification PRs net-negative.

- **2026-12-18: forbid lock poisoning (taint / latch-on-death) across shared-memory locks** (supersedes the L2 poison-on-death policy in the 2026-11-26 lock inventory below; new code must never introduce poison-on-death locks, and remaining legacy tainting locks are to be migrated to preallocated crash-safe layouts and removed).

  > 毒化是什么? 我们应该完整禁止毒化.
  >
  > 明确写进 decisitin. 禁止毒化.
  >
  > 现在就写进去.

  - Cross-process shared-memory data structures must be preallocated and crash-safe (so a writer killed by `SIGKILL` mid-operation leaves the structure consistent via single-store publication or fixed-slot invariants) and use self-healing `robust_shm_recovering_mutex` (or lock-free atomics) rather than tainting/latching the lock permanently `unrecoverable`.
  - Introducing any new poison-on-death / tainting `robust_shm_mutex(false)` lock or moving an existing structure onto a tainting lock is forbidden.
  - Remaining legacy tainting sites on `master` (`QUEUE`/`STACK` on `bpf_map_handler::map_lock`, and consumer-only `software_perf_event_data::resize_lock`; the `STACK_TRACE` site is resolved lock-free via #1135) must be migrated to preallocated crash-safe layouts in follow-up PRs before deleting the `unrecoverable` / `latch_dead_owner()` poisoning path from `runtime/include/robust_shm_mutex.hpp`.

- **2026-12-17: cache per-process CUDA device pointers in a process-local table instead of SHM `boost::unordered_map` across GPU maps** (#1280).

  > 立刻去做, 代码都要净减少. 之前旧的几个 PR 能不能也迁移过来?

  - Context: removes `pid_devptr_map` (`boost::unordered_map<int, CUdeviceptr>` in `managed_shared_memory`) from all 6 CUDA map backends (`nv_gpu_ringbuf_map`, `nv_gpu_shared_array_map`, `nv_gpu_shared_array_host_map`, `nv_gpu_array_host_map`, `nv_gpu_per_thread_array_map`, `array_map_kernel_gpu`) and removes unused `nv_gpu_ringbuf_map_impl::local_buffer`. Computes the non-kernel `array_map_kernel_gpu` device pointer directly from segment base + offset without caching, and stores mapped IPC/host-registered `CUdeviceptr` handles in a lock-free, trivially destructible `.bss` table (`g_local_gpu_devptr_cache`) keyed by per-instance `uint64_t cache_token` (zero new lock, zero `static` heap-owning C++ container, immune to SHM address-reuse aliasing; requires matching server and agent builds). The fixed table caps cached GPU map instances at 256 per process; lookups beyond the 256th distinct instance return `0` (unavailable) without re-running CUDA registration.

- **2026-12-17: bound `with_robust_shm_lock()` non-blocking retries to `16` attempts and require explicit maintainer approval before modifying `runtime/include/robust_shm_mutex.hpp`** (#1274; refines the 2026-11-26 hot-path `trylock` policy and lock gateway rule).

  > 改成16，纯粹写进 decisitiln 的，关掉，并且动这个文件要经过我同意
  >
  > 就先改成 16
  >
  > 别的不管，改

  - Context: `with_robust_shm_lock()`'s non-blocking helper path (`blocking == false`) uses `kNonBlockingTryLockAttempts = 16` zero-syscall `robust_shm_trylock_guard` retries (`~0.46 µs` worst-case bound under `SIGSTOP` on x86_64, `0` retries on `SIGKILL`/`EOWNERDEAD`, `0` uncontended overhead), while leaving `#1272`'s `perf_event_handler.cpp` producer ring retry (`128`) unchanged.
  - Any future modification to `runtime/include/robust_shm_mutex.hpp` (including lock primitives, retry bounds, recovery policy, or helpers) requires explicit maintainer approval before implementation or merge.

- **2026-12-16: replace `software_perf_event_data` per-thread `producer_shards` and TLS shard cache with direct writes into `consumer_buffer` guarded by `resize_lock` (L0) and `write_lock` (L1)** (#1272; replaces #1002; supersedes the `software_perf_event_data` TLS shard-cache / `shard_lock` entries in the 2026-11-26 lock inventory below and #1111) (DEPRECATED in part — superseded by the 2026-12-18 redlines #1280/#1283: the taint-on-death `resize_lock` and the dynamic Boost vector resize must migrate to a preallocated crash-safe flat layout; the direct-write simplification and the self-healing `write_lock` remain valid).

  > 代码量能不能减少并且修复问题?
  >
  > 这个没问题

  - **Deprecation note (2026-12-18):** the 2026-12-18 redlines (#1280, #1283) supersede the parts of this entry that rely on the taint-on-death `resize_lock` (a `robust_shm_mutex(false)` latched permanently `unrecoverable` when a `SIGKILL` lands mid-resize) and on the dynamic Boost `mmap_buffer.resize()` allocation; the 2026-12-18 entry names this consumer-only `resize_lock` as a legacy tainting site that must move to a preallocated crash-safe layout before the poisoning path is removed. The net-code-reduction direct-write design, the `PERF_RECORD_LOST` (`perf_sample_lost`) accounting, and the bounded self-healing `write_lock` (`robust_shm_recovering_mutex`) remain valid and aligned with the redlines.
  - Context: the maintainer approved removing `producer_shards` (accepting the resulting `software_perf_event_data` shared-memory layout change between matching server and agent builds) to replace #1002 with a smaller direct-write design.
  - Removes `software_perf_event_shard`, `producer_shards`, the 6-slot `initial-exec` TLS `software_perf_event_shard_cache`, cached TID + `pthread_atfork`, `SYS_tgkill` reclamation, `copy_buffer`, and `drain_producer_shards()` double-copy from `runtime/src/handler/perf_event_handler.{hpp,cpp}`.
  - Separates structural resize safety from producer serialization with strict lock order `resize_lock -> write_lock`:
    - `resize_lock` (L0 taint-on-death `robust_shm_mutex`, consumer-only) + atomic `buffer_state` (`UNINITIALIZED` / `READY` / `RESIZING`) protect `ensure_mmap_buffer()` (`mmap_buffer.resize()`), `has_data()`, and `mmap_size()`. A `SIGKILL` mid-resize latches `resize_lock` unrecoverable and leaves `buffer_state == RESIZING` so all callers fail closed without touching a torn Boost vector.
    - `write_lock` (L1 self-healing `robust_shm_recovering_mutex`) guards `output_data()` via bounded non-blocking `robust_shm_trylock_guard(write_lock, 128)` (zero syscalls, returns `-1`/`EBUSY` on timeout) and is acquired inside `resize_lock` only when growing `mmap_buffer`. Because `append_record_parts()` writes unpublished bytes before advancing `data_head` with `smp_store_release_u64`, a `SIGKILL`ed producer leaves `consumer_buffer` consistent and recovers automatically on `EOWNERDEAD`.
  - Tracks contention skips and ring-full drops in per-ring `lost_records` and emits standard Linux `PERF_RECORD_LOST` (`perf_sample_lost`) records on the next successful write so consumers never suffer silent loss.
  - Changes the `software_perf_event_data` shared-memory layout (requires matching server and agent builds), saves 256 bytes of `initial-exec` static TLS per thread, removes `getpid()`/`SYS_gettid`/`SYS_tgkill`/`pthread_atfork` and dynamic Boost SHM shard allocation from the producer hot path, and reduces per-event SHM from `O(threads * ring_size)` to `O(1)`.

- **2026-12-16: use approximate 1-bit CLOCK eviction in `LRU_HASH` while keeping the existing `(N + 1) * uint64_t` SHM layout unchanged** (#1246; refines #1136).

  > 没必要吧. 和 Linux 内核的近似 LRU 思路一致，并发吞吐高得多可以, 但是能不能不要改布局

  - Replaces `basic_bpftime_hash_map<true>`'s `O(N)` eviction scan and shared atomic lookup counter with 1-bit second-chance CLOCK eviction matching Linux `BPF_MAP_TYPE_LRU_HASH`, reusing `lru_data()[0]` as the CLOCK hand and `lru_data()[1 + idx]` as each slot's `0`/`1` reference flag so the shared-memory `data_buffer` size and offsets stay byte-for-byte identical to `master`.

- **2026-12-16: do not block pull requests over requirement-quote links or question phrasing**

  > 你通知一下 eunomia bof 巡检 agent, 过于严格, 原话和需求不需要这样卡.

  - A verbatim human quote in `## Requirement Source (Verbatim Human Quote)`
    does not require a public GitHub issue, discussion, or comment link, and a
    quote phrased as a question still counts when the pull request implements
    it.
  - Reviewers should judge pull requests on code correctness, tests, safety
    invariants, `DECISIONS.md` reversals, and actual scope/design rather than
    blocking solely over quote provenance or phrasing.

- **2026-12-16: delegate general BPF correctness and performance validation to upstream Linux kernel selftests and standard suites instead of hand-writing large Catch2 tests** (tracking [#1216](https://github.com/eunomia-bpf/bpftime/issues/1216); initial suite PRs #1192, #1218, #1219, #1223, #1190).

  > bpftime 的正确性测试要不要考虑一大部分不要自己写? 性能呢? 看看? 开一个 issue?
  >
  > 单元测试是不是说过尽可能拿 linux 内核单元测试承接, 而不是自己写?

  - General BPF ISA, verifier, map semantics, helper behavior, and baseline performance belong in upstream suites (`linux/tools/testing/selftests/bpf` — `verifier` and `test_maps`/`prog_tests`, `bpf_conformance`, unmodified `bcc/libbpf-tools`, and `microsoft/bpf_performance`) rather than duplicating them in `runtime/unit-test/`.
  - Self-written Catch2 unit tests in `runtime/unit-test/` are reserved strictly for `bpftime`-specific userspace behavior that upstream kernel tests cannot cover (shared-memory layout/recovery, `LD_PRELOAD` / zero-alloc hot-path redlines, dead-owner recovery, cross-process races, Frida/trap attach mechanics) and must stay short and lean.

- **2026-12-19: move attach and tail-call component tests out of `runtime/unit-test/` and drop generic helper/map cases covered by kernel selftests and bpf_conformance** (continues the 2026-12-16 kernel-selftest delegation and tracking issue #1394 workstream 1).

  > 立刻马上删掉 cpp runtime里面的东西
  >
  > 不要在 cpp 上面来费时间
  >
  > 必须每一个都是净减少
  >
  > runtime 的 unit test 也必须整理, 要么是 rust 的必要测试, 要么尽可能用内核测试替代, 要么移动出去.

  - The frida/trap eBPF attach suites (the former `attach_with_ebpf/` directory, including their eBPF objects) move to `attach/frida_uprobe_attach_impl/test/` as the `bpftime_attach_ebpf_tests` target, and the tail-call/PROG_ARRAY suites move to `attach/base_attach_impl/test/` as the `bpftime_tailcall_tests` target. Both stay registered with CTest and run in the existing runtime CI job; frida-independent cases still build where the frida backend is unavailable.
  - Generic userspace helper and map contracts already covered by upstream gates are deleted rather than duplicated: the prog/perf-array `get_next_key` walk, the generic `bpf_get_current_comm`/copy truncation cases, and the per-CPU value alignment case are covered by kernel `test_progs`/`test_maps`. The bpftime-specific cgroup-id cache publication and syscall avoidance, PRNG host-state isolation and fork reseeding, XDP userspace-buffer relocation and bounds, kernel/userspace tail calls and mmap array stride, fork/cache reset, per-thread slot, shared-memory layout, dead-owner recovery, helper-vs-syscall access origin, concurrency, and ring-buffer boundary tests are all retained in place.
  - The change is strictly net-negative, introduces no new test files beyond the relocated ones and no new CI workflow, and leaves `runtime/include/robust_shm_mutex.hpp` untouched.

- **2026-12-19: remove generic userspace map Catch2 tests that duplicate upstream kernel selftests, keeping only bpftime-specific userspace boundaries** (executes the 2026-12-16 kernel-selftest delegation above).

  > runtime 的 unit test 也必须整理, 要么是 rust 的必要测试, 要么尽可能用内核测试替代, 要么移动出去.
  >
  > 每一个 PR 都是必须净减少

  - Generic queue, stack, and hash CRUD duplicates are deleted in favor of the gating Linux v6.6 `test_maps` checks. `bloom_filter_map` and the hash large/stress/parallel cases are currently xfail in the upstream manifest, so retain compact local Bloom contract/distribution checks, large-key hash capacity and churn, and concurrent insert/read/delete coverage until their upstream replacements are gating.
  - Coverage that the kernel cannot reach is retained, not deleted: the hash-table dead-owner/SIGKILL stripe-recovery case moves verbatim into `test_hash_table_concurrent.cpp`, alongside the existing lock-free concurrency and all other bpftime-specific userspace tests (shared-memory layout and recovery, helper-vs-syscall origin, fork/cache reset, zero-allocation, errno preservation, ring buffer, and attach mechanics).

- **2026-12-16: every pull request and every `DECISIONS.md` entry must place the human author/maintainer's verbatim words first**

  > bpftime 也要和我们这些模板看齐，每个 pr 要求带上作者原话，写在 agent.md 和template和check之类的，另外decisition要求也是作者原话，必须是人类原话，人类原话最前面

  - The pull request template (`.github/pull_request_template.md`) opens with
    `## Requirement Source (Verbatim Human Quote)` and adds a
    `## Mechanisms & Simplicity` section; its checklist gates requirement
    intent alignment and mechanism value.
  - `CLAUDE.md`/`AGENTS.md` require the verbatim human quote first in both
    pull requests and `DECISIONS.md` entries.
  - `DECISIONS.md` places the `>` blockquote immediately after every entry
    title, before any technical context or follow-up bullets.
  - `.github/scripts/check_pr_template.py` enforces both rules through a pure
    CommonMark AST (`--decisions DECISIONS.md`), with zero regex.

- **2026-12-16: `DECISIONS.md` and `codecov.yml` stay at the top level; `compat/darwin/include/linux` and `include/bpf` move** ([#1233 comment](https://github.com/eunomia-bpf/bpftime/pull/1233#issuecomment-7761077265), [#1233 comment](https://github.com/eunomia-bpf/bpftime/pull/1233#issuecomment-7761084727)).

  > DECISIONS.md→ .github/DECISIONS.md，codecov.yml→ .github/codecov.yml， 不改.

  > [兼容/达尔文/包含/ Linux](https://github.com/eunomia-bpf/bpftime/tree/master/compat/darwin/include/linux) 和 include bpf 改掉

  #1233 moves them to `runtime/compat/darwin/include/linux` and `runtime/include/bpf`.

- **2026-12-16: keep the LPM_TRIE free-ring reuse grace window; do not recycle freed ring nodes ahead of fresh pool slots** ([#1236](https://github.com/eunomia-bpf/bpftime/pull/1236#issuecomment-7763178797), closed).

  > #1236（+118 / -16，3 文件）— 最长前缀匹配树（lpm_trie）释放节点优先从回收队列复用
  >
  > 解决什么：分配节点时优先从先进先出回收环拿刚释放的节点，而不是先把整块大节点池消耗完再回收，把活跃索引压在小窗口里。
  >
  > 卡点：2026-11-27 的 DECISIONS.md 当初刻意选择先消耗新槽，目的是拉长无锁读端的节点复用安全宽限期；改成优先复用会缩短无锁读宽限期，而实测性能提升很小。
  >
  > 建议：建议关闭（为了很小的收益去削弱无锁读安全窗口，不划算）。杀掉

- **2026-12-15: replace the redundant `epoch_seq` seqlock polling and `usleep` retries with a plain atomic session counter** (updates `epoch_state` in the 2026-11-26 L0 inventory)

  > epoch_seq 顺序锁 + 3 次重扫 + usleep 等待（runtime/src/attach/bpf_attach_ctx.cpp:90-212、runtime/src/bpftime_shm_internal.cpp:744-776, 1243-1263）：shm_lifecycle_lock 文件锁本身已经排除了共享内存会话切换竞争，外层又叠了一套顺序锁重扫，还在 LD_PRELOAD 代理初始化路径里调用了 usleep(1000) / usleep(50000)，与“构造初始化路径不睡眠”红线冲谁干的
  >
  > 开，净删除

  `shm_lifecycle_lock` already serializes SHM session reset against agent initialization and `dlopen()` attach, and `is_map_referenced_by_prog()` runs inside the syscall server under `deferred_map_close_mutex`, so the odd/even seqlock retry loops and `usleep(1000)` / `usleep(50000)` stalls in `read_stable_epoch_seq()`, `init_attach_ctx_from_handlers()`, and `is_map_referenced_by_prog()` are redundant and violate `runtime/agent/AGENTS.md` ("Never sleep/poll in the constructor init path"). Keep `bpftime_global_epoch_state::epoch_seq` as a single-load monotonic atomic counter for session-change detection. `refresh_attach_session()` (agent IPC `refresh`, `bpftime_agent_control()` and `force_reinit=1`) takes the same shared non-blocking `shm_lifecycle_lock` (a new L3 call site) and returns `-EAGAIN` while a server holds it exclusively, so every handler scan the seqlock used to guard now runs under that lock.

- **2026-12-15: no new files or directories at the top level, and no changes to the top-level `README.md`** ([#1233](https://github.com/eunomia-bpf/bpftime/pull/1233)).

  > 禁止建立新的顶层文件和文件夹以及改顶层readme

  New files and directories go under an existing top-level directory.

- **2026-12-15: short-window TID wraparound reuse does not justify speculative generation tracking** ([#1222](https://github.com/eunomia-bpf/bpftime/pull/1222#issuecomment-7727493085), closed).

  > 是不是说过明确不考虑复用？
  >
  > 写进去，严格禁止。还有啥为了非真实生产出现的叠加机制的？揪出来，并且确保 mr tempalte 需要填写真实触发场景

- **2026-12-15: fold new tests into the existing test file when a change only modifies existing code** ([#1176](https://github.com/eunomia-bpf/bpftime/pull/1176#issuecomment-7720636885), [#1178](https://github.com/eunomia-bpf/bpftime/pull/1178#issuecomment-7720637371); stated in `CLAUDE.md` and the pull request template by [#1208](https://github.com/eunomia-bpf/bpftime/pull/1208)).

  > https://github.com/eunomia-bpf/bpftime/pull/1176/changes 这几个, 不要创建新的 python 测试文件, 以后最好不要创建新的测试文件, 除了必须或者已经创建新的代码文件呢
  >
  > 包括别的 PR 也有类似的问题, 都改改, 这个记录进去, 所有 repo 都要注意

- **2026-12-14: archive and remove legacy kernel `daemon/` mode from `master`** (archived in Git history at commit `f6b464f`).

  > daemon 方式直接归档并且移出去?
  >
  > 这个改成用 rootless 的 scecomp 工作. 别的修. 论文当时的 deepflow 就指向旧的代码.

  Unprivileged userspace `syscall-server` (including rootless
  `BPFTIME_GO_SECCOMP=1` and `BPFTIME_RUN_WITH_KERNEL=true`) and `agent`
  preload mode are the supported paths; `example/otel-ebpf-profiler` moves to
  rootless seccomp userspace mode, and the historical paper
  `benchmark/deepflow/` points to archived commit `f6b464f`.

- **2026-12-14: a new environment variable needs a maintainer's agreement** ([#1187](https://github.com/eunomia-bpf/bpftime/pull/1187#issuecomment-7716670663)).

  > 另外要写进去一条规则, 新增新的环境变量也需要同意

  Restates the 2026-11-26 rule below for environment variables; `usage.md`
  lists every `BPFTIME_*` variable the runtime reads.

- **2026-12-19: combine on-CPU and out-of-process wall-clock sampling by default with no new environment variable** ([#1356](https://github.com/eunomia-bpf/bpftime/pull/1356), superseding the earlier opt-in flag discussion from #1128).

  > 不要引入新的环境变量。如果可以的话就用这个方式作为 cpu 采样的默认。
  >
  > 能不能 wall 和 on cpu 结合

  - **Combined default, zero new knobs**: When a software `PERF_COUNT_SW_CPU_CLOCK` / `PERF_COUNT_SW_TASK_CLOCK` BPF program is attached, running (on-CPU) threads are sampled by Linux `perf_event_open` while blocked (off-CPU) threads are sampled out of process from user `sp`/`pc` in `/proc/<pid>/task/<tid>/syscall` plus a bounded `process_vm_readv` stack snapshot; running lines in `/proc/<tid>/syscall` are skipped so active threads are never double-sampled, and no new `BPFTIME_*` environment variable is added.
  - **Bounded multi-thousand-thread scaling**: Targets live in a fixed preallocated `std::array` table (`MAX_WALL_TARGETS = 2048`, zero runtime heap growth) populated main-threads-first (`tid == pid`). Each tick visits main threads first at their full configured rate and rate-bounds background blocked threads (`<= 500/s` total, `<= 16/tick`) so thousands of idle worker threads cannot saturate collector CPU or buffers, while active background threads still receive full kernel on-CPU perf sampling. System-wide specs only wall-sample registered alive agent PIDs.

- **2026-12-18: `STACK_TRACE` is fully lock-free with a preallocated slot pool, atomic bucket indices, and a tagged lock-free free list (zero mutexes)** ([#1135](https://github.com/eunomia-bpf/bpftime/pull/1135); supersedes the 2026-12-13 64-stripe `robust_shm_recovering_mutex` design for this map and moves `STACK_TRACE` into the L0 lock-free layer of the lock inventory below).

  > 为啥还有锁? 这个本质上是啥
  >
  > 对啊, 立刻做, 别问我

  `stack_trace_map_impl` keeps `should_lock = false` and maps everything once in the constructor: `buckets` is a fixed table of atomic slot indices (`UINT32_MAX` means empty), and `slots` is one contiguous preallocated `uint64_vec` of `max_entries + 64` fixed slots whose word 0 is either the published frame count or the index of the next free slot, forming an embedded Treiber-style lock-free free list headed by a 64-bit tagged `free_head` (32-bit monotonic ABA tag plus slot index). Lookups take one acquire load; deletes take one atomic exchange and a free-list push; `fill_stack_trace()` fills a privately popped slot and publishes it with one compare-and-exchange (without `BPF_F_REUSE_STACKID`) or one atomic exchange (with it), returning `-EEXIST` on a lost non-replace race and `-E2BIG` only when the spare pool is spent, matching Linux `kernel/bpf/stackmap.c`'s freelist-exhaustion errno and fixed-slot `pcpu_freelist` design. A writer killed between pop and publish leaks at most one spare slot without blocking anyone; no post-construction shared-memory allocation and no lock of any kind remain.

- **2026-12-13: unify `LRU_HASH` onto preallocated fixed-slot `bpftime_hash_map` stripes and drop dynamic Boost `lru_var_hash_map`** ([#1136](https://github.com/eunomia-bpf/bpftime/pull/1136), confirmed in [this comment](https://github.com/eunomia-bpf/bpftime/pull/1136#issuecomment-7682613998); moves `LRU_HASH` off the L2 `bpf_map_handler::map_lock` onto the `bpftime_hash_map` L1 recover-and-continue write stripes approved in #1020).

  > 我们现在还有啥 PR 能处理? 有啥是不是过度设计导致的一堆问题? 运行时开关是不是太多了? 还有啥残留的? 比如说 6? 能不能都并行开 MR 解决?
  >
  > 4 个净降复杂度 / 消 Four-Zeros 债的 Ready PR 这些必须是净减少代码

  - Replaces the Boost.Interprocess `unordered_map` + `shared_ptr` + global
    L2 `map_lock` backend with the constructor-preallocated
    `basic_bpftime_hash_map<true>` (`should_lock = false`, lock-free lookups,
    zero post-construction dynamic SHM allocation, net -392 lines), accepting
    the eviction-heavy insert scan trade-off in exchange for eliminating
    hot-path dynamic SHM allocation and global lock tainting.

- **2026-12-13: opt-in generic out-of-process async BPF execution (`BPFTIME_ASYNC_EXEC`) with per-slot overflow per-CPU scratchpad (`real_ncpu + K`), positive allowlist rules, and configurable stack snapshot size** (#1141; refines the 2026-11-27 `#1028` per-CPU slot layout only when explicitly enabled).

  > 代表啥：机器人检查到新 PR 推翻了旧决策，按仓库规矩它无权放行，必须你在 DECISIONS.md 写明“只在开启 BPFTIME_ASYNC_TAIL_CALL 时允许额外槽位，默认关闭时仍严格维持 1:1”。这个同意 带上我的原话
  >
  > 我说把 vcpu 扩展变成 cpu 加上操为
  >
  > 本质上，任何通用的 ebpf 都可以选择异步
  >
  > 另外异步也允许按照 prog name 指定什么异步什么不异步之类的
  >
  > 另外还可以有一个 snapshot 的机制，允许配置 snap shot 多少字节，按这个做并且测试不同后配置，你看看怎么做代码整体最简单，最少，性能最好，比上面两个开销都小而且都好
  >
  > 改，压缩，功能不变，性能不变或者更好。exlude 好像可以不用？你想想？
  >
  > “命中 :N 规则的链把 per-CPU map 当私有交接 scratchpad，不做用户态求和”，

  - **Default-OFF invariant (`BPFTIME_ASYNC_EXEC` unset).** Strict `1:1`
    layout with `real_ncpu` vCPU slots and `real_ncpu` per-CPU map columns,
    unchanged `bpftime_vcpu_locks` and `try_lease_vcpu()`, and zero extra SHM
    allocation — identical to `#1028`.
  - **Opt-in generic async mode (`BPFTIME_ASYNC_EXEC` set).** Any read-only
    BPF program (uprobe, tracepoint, standalone or `bpf_tail_call` chain) may
    opt into out-of-process execution via positive allowlist
    `BPFTIME_ASYNC_EXEC` (`<glob_or_#index>[:nth]`: `:0`/omitted on name =
    entry offload, `:1..32` = N-th `bpf_tail_call` offload; unlisted programs
    remain synchronous by default without needing `!` exclusion rules),
    `BPFTIME_ASYNC_EXEC_QUEUE_SIZE` (power of 2 in `[16, 512]`, default
    `128`), and `BPFTIME_ASYNC_EXEC_STACK_SIZE` (`0..65536` bytes, default
    `16384`; auto `0 B` for programs that do not call `probe_read*` or
    `bpf_tail_call`). Keeps `bpftime_vcpu_locks` (`[0, real_ncpu)`) untouched
    for `:0` collector runs, non-tail-call, and unmatched programs while
    pairing each ring slot `i ∈ [0, K)` 1:1 with a
    `robust_shm_recovering_mutex` (L1) and internal overflow column
    `real_ncpu + i` in `PERCPU_ARRAY`/`PERCPU_HASH`. Matched `:N` (`N >= 1`)
    tail-call chains treat their per-CPU map columns
    `[real_ncpu, real_ncpu + K)` strictly as private Stage-0-to-continuation
    handoff scratchpads (including on events that stay synchronous because a
    runtime index does not match or `:N` has not been reached), not as
    userspace-summed per-CPU counters. Captures bounded stack snapshots via
    per-thread cached `/proc/self/maps` + `pthread_atfork`, clamps
    `bpf_perf_event_output()` to `[0, real_ncpu)`, falls back synchronously
    when saturated (preserving live slow-collector slots), and drains inline
    from existing collector syscalls with zero extra threads.

- **2026-12-05: ROCm map helper worker** ([#407](https://github.com/eunomia-bpf/bpftime/pull/407)).

  > 把前三个做了。另外我就是maintainer，我接受第四种做法

  The maintainer approved the opt-in ROCm worker polling coherent requests,
  sleeping while idle, and joining after instrumented dispatches finish.
  Preallocated Hash helpers reuse the same channel and the existing Hash
  backend.

- **2026-11-29: accept MEMLOCK setup for loaders served by the userspace syscall server.**

  > 你要确保这些做好并且部署好, 总之想办法测试

  bpftime maps reside in shared memory. A permission-denied current-process
  MEMLOCK setter is acknowledged in pure userspace mode, with native
  validation and truthful physical-limit queries. Mixed kernel mode and other
  resources remain native. The unchanged eCapture release is the integration
  target.

- **2026-11-29: helper 80 uses a process-wide cgroup-v2 identity snapshot** (tracking #1083; direction relayed November 30).

  > 这个怎么办? 不能缓存?

  The maintainer asked this. The relayed decision selects the #996
  PID-namespace pattern: resolve `/proc/self/cgroup` and the cgroup directory
  inode on a cold call, publish a process-wide atomic ID, and reset it in the
  existing atfork child handler. Later calls use the snapshot without
  filesystem work. Cgroup migration after publication deliberately keeps the
  parent using its old ID, including per-thread moves; a fork child or new
  executable starts a new cache; document this difference from the kernel's
  per-call `task_dfl_cgroup(current)` lookup. Concurrent cold calls may resolve
  before the first publication, which wins. This permits the cold filesystem
  work; it adds no per-event syscall, new lock, thread or constructor.

- **2026-11-28: submit changes directly as pull requests; an issue is optional.**

  > 1 小时上限截断? 以后不需要开 issue, 记住, bpftime 里面误导的规则要改改. 直接开 PR 就好,

  Describe the problem, design, validation and any open design questions in
  the pull request directly. (Corrected 2026-12-20: do not block implementation on pre-approval;
  merging a new mechanism still requires maintainer agreement.)

- **2026-11-28: forbid unnecessary mock tests; exercise real binaries, shared memory, and runtime paths directly.**

  > 记住, 禁止不必要的 mock 测试, 这个话也需要作为规则提交到仓库

  Regression and integration tests must run the real `bpftime` libraries,
  shared-memory handlers, BPF maps/helpers, attach backends, and target
  workloads rather than fake CLI/script stubs, `sed`/`awk`-sliced production
  scripts, source-text regex checks, or mock harnesses that substitute away
  the component under test. Fault injection is reserved strictly for
  deterministic crash or OS failure states (such as `fork` +
  `SIGKILL`/`SIGSEGV` while holding a shared-memory lock) that normal
  execution cannot trigger reliably.

- **2026-11-28: ptrace injects the existing loader and workload shared libraries when preload does not take effect.**

  > 不是, 我说的是注入 .so, 其他都不用 ptrace
  >
  > loader 和 agent 都是用 ptrace 注入 .so, 如果 LD PRELOAD buwork

  The syscall server keeps its in-process emulation and the workload keeps its
  existing probe runtime. The injector entry retains the syscall-server
  library after its constructor initializes it.

- **2026-11-27: one shared-memory slot per CPU, leased lazily across the outermost `bpftime_prog_exec`, borrowing the next free slot when a preempted holder has it** (#1028; supersedes the 2026-11-27 `#1001` lock-free `PERCPU_ARRAY` entry below and registers `bpftime_vcpu_locks` in L1 of `robust_shm_mutex.hpp`).

  > 这直接说明上游 PerCPURecord 从设计第一天起就要求整条多级尾调用回溯期间独占槽位、绝不允许并发覆盖；内核靠「preempt_disable + bpf_prog_active + 双表隔离中断」保证了这一点，而用户态一旦完全去掉槽位互斥，普通时钟中断抢占就会直接打破这个前提。那么用户态应该怎么做? 直接全局锁还是?
  >
  > 或者全局概念上说, 是不是我们有一个虚拟的 cpu, 数量和真实 cpu 相同(避免动态分配), 但是实际上会在每个入口 assign 到活跃的 cpu 上面? 能 match 的就 match, 那么和进程关系是什么? 具体是什么形态?
  >
  > 是通用的机制, 不是 adhoc 的吗? 以后别的 per cpu map 也是复用? 对于所有的都生效, [profiler] 能不能尽可能不要改?
  >
  > 该修掉的都修, 并且要测试, 尽可能最小修改, 生产代码增加不超过 50-100? 或者尽可能不要增加?
  >
  > 用真实 libbpf 工具端到端测一下 possible 文件, 也要用真实的 otel profiler 跑一下试试; 另外, 确保记录一下, 所有读取 cpu id 的都应该走这个 vcpu 吧?
  >
  > 是不是假如我们还是回到原先的, 没有多的槽位, 通过退避 + lock 的方式代码改动最小? 我们为啥不 spin lock 之类的? 说说? 很多问题都是改动 vcpu 引起的?
  >
  > 每个 CPU 一个槽位，不是拿不到可以试试下一个槽位吗
  >
  > 借槽：不用额外列，去借别的 CPU 空着的槽，也不丢。但数据会记到别的 CPU 名下，而且会把那个 CPU 自己的线程挤走，你之前否掉了。我觉得没问题
  >
  > 就是之前的版本, 我们是直接回到之前的 commit 还是?

  - **Problem.** Userspace cannot disable kernel preemption like
    `preempt_disable()`. An unguarded per-CPU slot lets a timer-preempted
    thread and the incoming thread on the same core clobber multi-tail-call
    `PERCPU_ARRAY` scratch state, such as 16 KB stack-unwinder records.
  - **Slots.** Instead of unconditional entry locks (`#730`/`#937`) or a
    global lock, `bpftime_shm` holds one `robust_shm_recovering_mutex` slot
    per possible CPU (`bpftime_vcpu_locks`).
  - **Lease.** `bpftime_prog_exec` still takes zero locks and makes zero
    `sched_getcpu()` calls on entry.
    - On the first `my_sched_getcpu()` inside an outermost exec
      (`PERCPU_ARRAY`, `PERCPU_HASH`, `bpf_get_smp_processor_id()`), the
      thread `try_lock`s its own CPU's slot.
    - If a preempted holder still has it, the thread borrows the next free
      slot after it, which belongs to another CPU.
    - It keeps the slot across all nested tail calls until
      `bpftime_leave_bpf_exec()`.
    - Only with every slot busy do that exec's per-CPU accesses fail, counted
      in `shm_trylock_skips`.
  - **Borrowing.** A borrowed slot's values are counted under the other CPU,
    and that CPU's own thread may then borrow the next slot. Sums over CPUs
    stay exact, and the slot stays exclusive, so no scratch is shared.
  - **Layout.** Per-CPU maps keep one column per possible CPU, each CPU's
    value rounded up to 8 bytes as in the bpf syscall layout. Tools read the
    real CPU lists.
  - **CPU ids.** Every CPU id a BPF program reads is its leased slot:
    per-CPU map columns, `bpf_get_smp_processor_id()` and the
    `BPF_F_CURRENT_CPU` perf ring. Perf output without a lease uses the real
    CPU.
  - **No slots.** Without slots (no global shm, or a segment from an older
    version), programs see the real CPU.
  - **Replaces.** This replaces the extra-slot design that an earlier revision
    of #1028 tried: `ceil(possible CPUs * BPFTIME_VCPU_RATIO) + 1` slots,
    with the `possible` and `online` lists mocked to match.

- **2026-11-27: `HASH_OF_MAPS` stores its inner map ids in `bpftime_hash_map`** (supersedes `HASH_OF_MAPS` in the L2 `bpf_map_handler::map_lock` line of the lock inventory below).

  > HASH_OF_MAPS 建在 var_hash_map 上 value 只是 4 字节的 map id，改建在 bpftime_hash_map 上 小 这个先改动
  >
  > HASH_OF_MAPS 那个也去做, 做完去 review 一下别的部分

  `hash_map_of_maps_impl` moves from `var_size_hash_map_impl` (a Boost
  `unordered_map` under `map_lock`) to the preallocated `bpftime_hash_map`
  that `HASH` uses, and sets `should_lock = false`: helper lookups take no
  lock, and the syscall-only updates and deletes take the
  recover-and-continue write stripes (#1020). The syscall lookup of both
  map-in-map types no longer takes `map_lock` either: array slots are never
  freed, and the hash variant copies the 4-byte inner id while
  `bpftime_hash_map::find_slot` still checks the slot generation, so a
  concurrent delete and slot reuse restarts the walk instead of returning
  another key's id. `bpftime_hash_map` writes and reads an aligned 4-byte
  value with one access, so a lock-free lookup never reads a half-written
  inner id.

- **2026-11-27: `LPM_TRIE` lookups take no lock; writes take one recover-and-continue lock over a preallocated node pool** (supersedes `LPM_TRIE` in the L2 `bpf_map_handler::map_lock` line of the lock inventory below; replaces the 64 prefix shards of #1021).

  > LPM_TRIE 怎么做
  >
  > 目标：查找完全不拿锁，因此任何争用都不会让查找失败；持有者死掉也不会坏，所以不需要毒化。
  >
  > 1. 节点放进预分配的池子里。创建 map 时一次性分配 `2*max_entries` 个定长节点（叶子不超过 `max_entries` 个，中间节点不超过 `max_entries - 1` 个）。每个节点存前缀长度、状态、两个子节点下标、前缀数据和 value。节点之间用 `uint32_t` 下标连接，不用 `offset_ptr`，运行时也不再调用 Boost 分配器。
  > 2. 写操作拿一把锁，用"恢复后继续"的规则。插入时先把新节点完整写好，再用一次写把它挂到父节点上；删除时用一次写摘下来。所以持有者死在任何一步，树都是完整的，最多漏一个节点，和 HASH 的情况一样。LPM 表的写很少（比如 profiler 只在 mmap/munmap 时写），一把锁就够，#1021 的 64 片分片也就用不上了。
  > 3. 读操作用 seqlock，不拿锁。写的人在修改前后各把版本号加一；读的人读之前和读之后各看一次版本号，变了就重读，重读几次还不行就返回 NULL。写的人如果死在中途，版本号会停在奇数，下一个写的人拿锁时发现上一个持有者死了，就把它修回偶数。
  > 4. 被删的节点不要马上复用。查找返回的是指向节点里 value 的指针，eBPF 程序可能在 helper 返回后还在读。内核靠 RCU 保证这个指针在读的期间有效；我们改成先进先出的空闲链表：一个节点被释放后，要再经过很多次释放才会被重新分配。这起到隔离期的作用，虽然不是 RCU 那样的硬保证，但实际够用；而且节点池一直映射着，就算读到复用中的节点，也只会读到旧数据，不会崩。
  > 5. 怎么验证：
  >    * 用 otel profiler 实测，对比 master 和改后"查找因为锁失败"的次数（`shm_trylock_skips`）以及查不到的次数；
  >    * 单元测试覆盖三种情况：多个线程查找的同时有线程不停插入和删除；写的人死在中途（用 #1020 那种 fork 加 SIGSEGV 的办法）；同一个 PID 的多线程查找。去做.

  `lpm_trie_map_impl` keeps `should_lock = false`. At creation it allocates
  `2 * max_entries` fixed nodes (at most `max_entries` leaves and
  `max_entries - 1` intermediate nodes) linked by `uint32_t` indices; no
  Boost allocator runs after creation. Writes take one
  `robust_shm_recovering_mutex` (L1): `try_lock` on helper paths, which skips
  and counts on contention, and a blocking lock on syscall paths. As in
  kernel `lpm_trie.c`, an insert builds its nodes completely and links them
  with one store, and a delete unlinks with one store, so a writer that dies
  at any step leaves the tree intact; it leaks at most the two nodes it held
  and may leave the entry count one high. Freed nodes enter a FIFO ring and
  are recycled only after every node freed before them, so a value pointer
  returned by a lookup stays readable until the ring cycles. A lookup records
  the ring's free position before its walk and retries if allocation passed
  that position by the end, since only then can a node freed during the walk
  have been rewritten; after 8 attempts it returns NULL and counts in
  `shm_trylock_skips`. This is the before-and-after version check of point 3
  below, using the ring positions as the version: they never stay odd after a
  writer dies, so no repair step is needed. An update of an existing key still
  writes the value in place.

- **2026-11-27: `bpftime_hash_map` write stripes recover from a dead owner instead of poisoning** (#1020; supersedes the `bpftime_hash_map` stripes in the L2 line of the lock inventory below, which move to the L1 recover-and-continue policy) (DEPRECATED in part — superseded by the 2026-12-18 zero-lock-poisoning redline #1283: the allowance that Boost-container maps keep poison-on-death no longer applies; all maps must use lock-free atomics or self-healing locks).

  > 修复 robust_shm_mutex.hpp try_lock EOWNERDEAD 漏 unlock 及 bpftime_hash_map.hpp 分片单槽位回滚自愈（消除子进程被杀后 pid_events 永久 EBUSY）+ DECISIONS.md
  >
  > 是不是最好的方式, 就是完全不应该毒化? 尽可能不要 boost 容器?
  >
  > HASH/PERCPU_HASH 已经是定长槽位 只把毒化改成"恢复后继续"，替代 #1020 约 10 行 改. 我们是不是默认size 多预留 16 个或者向上取整一下之类的怎样?
  >
  > 你只做 hash 改动, 不需要构建测试, 直接改 pR 就好
  >
  > upsert/erase 两处改用新函数。和 master 相比，生产代码 +50/-10。为啥还是这么多?

  - **Deprecation note (2026-12-18):** the recover-and-continue stripe policy in this entry is retained and reinforced by the 2026-12-18 redlines (#1282, #1283), but its final sentence ("Maps built on Boost containers keep poison-on-death.") is superseded: lock poisoning (taint / latch-on-death) is now completely forbidden for every map, including Boost-backed maps. Remaining Boost container maps must migrate to preallocated crash-safe flat layouts, after which the `unrecoverable` / `latch_dead_owner()` poisoning path is deleted from `runtime/include/robust_shm_mutex.hpp`.
  The `HASH`/`PERCPU_HASH` write path never leaves a bucket chain broken: an
  insert publishes the new slot with one release store to `head_idx`, an
  erase unlinks with one store, and the slot free list is lock-free. A writer
  that dies at any step therefore leaves every chain intact and leaks at most
  one slot, with `_count` one higher. The 64 stripes are
  `robust_shm_recovering_mutex`, a `robust_shm_mutex` whose
  `lock()`/`try_lock()` mark the mutex consistent on `EOWNERDEAD` and continue
  instead of latching; the call sites keep `with_robust_shm_lock`
  (`try_lock` on helper paths, which still skips and counts on contention,
  blocking `lock` on syscall paths), so a dead owner no longer leaves 1/64 of
  the map returning `EBUSY` for the session (the `pid_events` case after a
  child is killed). No per-step journal, no pool lock and no extra
  preallocated slots: a reserve cannot absorb the leak while the slot and
  `_count` drift together, and a leak only shows once the map is full. Maps
  built on Boost containers keep poison-on-death.
  `robust_shm_mutex::try_lock()` already unlocks a dead owner's mutex through
  `latch_dead_owner()` and is unchanged.

- **2026-11-27: generic remote control-plane bridge (`bpftime-remote-host`, `BPFTIME_REMOTE_HOST`), macOS ARM64 preload agent, and zero-fork Linux VM tooling** (#1005, #1006, #1008, #1010, #1013).

  > 如何真实的把 bpftrace 和 bcc 以及别的 ebpf 工具, 在 macos 上面用 bpftime 跑起来? 不是替代, 确保真实弄好并且能 work?
  >
  > 控制面跑虚拟机里面是部署更方便?
  >
  > 最好能不用 fork, 但也要真实能追踪 macos 上面的东西?
  >
  > bpftime 本身对 otel ebpf profiler 支持的 example 是不是也要修? 实际上已经基本支持了? 你看看? 是不是也可以测试一下? 在 mac 和 linux 上面?
  >
  > 分开去做; 开的 PR 都要注明是 otel / linux / macos, 的 tag; 尽可能减少不必要的改动
  >
  > 解释一下, 你这个做法本质上是把 bpftime 转化成了 remote 的?
  >
  > 那我们要改名, 确保这个 remote 机制是通用的 remote 机制? 也就是trace 别的机器也行?

  Unmodified Linux eBPF control-plane tools (`bpftrace`, `bcc`, `libbpf`,
  `opentelemetry-ebpf-profiler`) trace remote Linux or macOS processes
  through an OS-neutral client-server control-plane bridge while keeping the
  data plane (`libbpftime-agent.{so,dylib}`, Frida inline hooks, JIT, maps,
  ring buffers) in local shared memory on the target host:
  1. **Generic remote protocol (`BPFTIME_REMOTE_HOST`, `BPFTIME_REMOTE_TOKEN`, `BPFTIME_ENABLE_REMOTE_BRIDGE`)**: `libbpftime-syscall-server.so` forwards
     control operations (`hello`, `proc_check`, `proc_maps`, `fetch_elf`,
     map/prog/perf_event/link ops, `spawn_cmd`/`resume_cmd`, and bounded
     `subscribe_events` streaming) over length-prefixed frames to
     `bpftime-remote-host` (built on both Linux and macOS; Linux serves real
     `/proc` and target ELF bytes, macOS synthesizes `/proc/<pid>/maps` and
     64-bit stub ELFs with `.symtab`/`.note.stapsdt`/ARM64 `.eh_frame`).
     `bpftime-remote-host` binds `127.0.0.1` by default and requires
     constant-time 256-bit `BPFTIME_REMOTE_TOKEN` verification on every
     connection before accepting any operation. When `BPFTIME_REMOTE_HOST` is
     unset, `libbpftime-syscall-server.so` incurs zero runtime overhead.
  2. **macOS ARM64 preload constructor & optional `BPFTIME_ENABLE_AGENT_IPC_SERVER`**: `libbpftime-agent.dylib` initializes synchronously once from a
     `dyld` constructor (returning immediately with zero syscalls/files when
     SHM is absent, zero FIFO/startup waits, reusing the opt-in
     `BPFTIME_ENABLE_AGENT_IPC` socket at
     `$TMPDIR/bpftime-agent-<pid>.sock`). On Apple Silicon macOS,
     `tools/macos_vz_vm/` (`bpftime-vz` + `bpftime-macos`) runs the stock
     ARM64 Linux control plane inside a rootless `Virtualization.framework`
     VM on top of `BPFTIME_REMOTE_HOST`.
  3. **Delivery split**: shipped as separate minimal single-purpose pull
     requests tagged with `otel`, `linux`, and `macos` GitHub labels,
     alongside updating `example/otel-ebpf-profiler` to run in rootless
     userspace mode on Linux and macOS.

- **2026-11-27: remove `has_pending_uprobe` latch and defer `shm_lifecycle_lock` on `dlopen()`** (#970 follow-up; closes #1016).

  > 稳态每次 dlopen() 引入 3 个内核 syscall + 3 把锁 + 全表扫描：删掉门控后，Python import 期间成百上千次正常 dlopen() 每次都会构造 shm_lifecycle_lock（执行 open("/tmp/bpftime_shm_lifecycle.lock") + flock() + close() 三次真实 syscall）并拿 detach_mutex、ctx_mutex 扫全量 SHM。会造成什么问题?
  >
  > 直接说说, 这是我和另外一个的讨论. 这个一套是不是都该直接删掉?
  >
  > 减法替代 #1016：删掉 bpf_attach_ctx.hpp 的 has_pending_uprobe 闩锁，dlopen 在 try_to_lock(detach_mutex + ctx_mutex) + is_module_mapped 命中未挂项时才懒拿 shm_lifecycle_lock + 更新 DECISIONS.md 立刻做, 做好代码写立刻开 PR

  Delete the process-local `has_pending_uprobe` / `has_pending_uprobes()`
  latch introduced in #970 instead of adding a shared-memory generation
  counter (#1016): a boolean set only from startup `-ENOENT` misses uprobe
  links registered in SHM after target startup. On outermost successful
  non-`RTLD_NOLOAD` host `dlopen()`, the agent takes only non-blocking
  process-local `try_to_lock(detach_mutex)` + `try_to_lock(ctx_mutex)`, skips
  already-instantiated and unmapped DSOs (`is_module_mapped`) in memory (`0`
  syscalls, `0` heap allocations), and lazily acquires shared
  `shm_lifecycle_lock` (`LOCK_SH | LOCK_NB`) only when an uninstantiated
  mapped uprobe actually needs to be attached.

- **2026-11-27: the probe-read window is configurable and capped at 512 bytes in static TLS** (#984).

  > bpftime 我们现在 probe read 是不是有缓存? 这个大小长度和方向是不是动态配置更好? 你想想? 这个窗口默认值多少比较好?
  >
  > 这个能配置吗? 我觉得要能动态配置
  >
  > 先限制在 512

  `BPFTIME_PROBE_READ_WINDOW_BYTES` (0–512, default 512; 0 disables the
  window) and `BPFTIME_PROBE_READ_LOOKBEHIND_BYTES` (default 64, at most the
  window size) are read at startup. The per-thread window stays in
  `initial-exec` TLS, so a probe read never allocates, and 512 bytes keeps a
  late `dlopen()` of the agent inside glibc's static-TLS surplus. A larger
  window needs storage outside TLS and a new decision.

- **2026-11-27: no per-CPU execution locks (`bpftime_cpu_exec_locks` / `bpf_cpu_execution_guard`); `PERCPU_ARRAY` stays lock-free with lazy per-invocation CPU ID pinning** (#730, #937).

  > bpf_cpu_execution_guard 每次无条件调 sched_getcpu() + 跨进程 ROBUST 锁加解锁（第二大头，约 90–130 ns）有必要这个吗? per-CPU 状态的程序 也不需要吧? 我觉得我们用户态不应该考虑 cpu, 而是所有的 cpu 模型都会被映射到thread?
  >
  > sched_getcpu() 在 PERCPU_ARRAY / PERCPU_HASH 里面那是不是也行?
  >
  > 在第一次真正进入 PERCPU_ARRAY / PERCPU_HASH（即 my_sched_getcpu()）时按需调一次并 trylock， 是不是原先就是这样的? 为啥当时改了? 追溯一下完整历史
  >
  > PERCPU_ARRAY 完全不拿锁我觉得要.
  >
  > Scratch 大结构体被抢占踩脏：线程 A 在核 3 调 lookup 拿到 &data[0][3] 写了一半被时钟中断切走，线程 B 被调度上核 3 调 sched_getcpu() 也会拿到同一个 &data[0][3] 把 A 的半截事件覆盖掉，A 恢复后发进 ringbuf 的就是拼装脏数据。内核会出现这样的吗
  >
  > 修了吗? 代码是不是要显著减少? 这个 descision 也需要写进去避免再次弄乱

  Remove `#730` and `#937`'s global `bpf_cpu_execution_guard` and
  `bpftime_cpu_exec_locks` from `bpftime_prog_exec` and shared memory
  (superseding `bpftime_shm::cpu_exec_locks` in L1 below). `bpftime_prog_exec`
  must never call `sched_getcpu()` or take any per-CPU lock on entry;
  `PERCPU_ARRAY` stays completely lock-free (`should_lock = false`), matching
  the pre-`#730` `#298` design and Linux kernel `migrate_disable()` /
  sleepable-uprobe semantics where per-CPU slots are not mutex-serialized
  across preempted tasks. Only when a running BPF program actually calls
  `my_sched_getcpu()` (`PERCPU_*` maps, `bpf_get_smp_processor_id`,
  `bpf_perf_event_output`) is the logical CPU queried once and cached in a
  `thread_local int` for the duration of that outermost `bpftime_prog_exec`
  call (`0` locks, `0` atomics, `0` syscalls, and `0 ns` `sched_getcpu()`
  cost for programs that do not touch per-CPU state).

- **2026-11-27: explicitly requested ROCm Array helper channel** ([#407](https://github.com/eunomia-bpf/bpftime/pull/407)).

  > 请参考CUDA上访问Maps的实现，实现ROCm的map访问：通过自旋锁在共享内存上实现一个简单的channel拿来实现helper。先调研并给我方案。
  >
  > 请先实现array map

  The author requested the shared-memory spinlock protocol and then
  authorized its Array implementation in the development session. This records
  the session authorization and its narrow scope:
  `BPFTIME_ENABLE_ROCM_ATTACH` (off by default), explicitly started through
  `bpftime start --rocm`, with an active Array probe. The CPU worker polls the
  coherent channel, sleeps between idle polls, and is joined only after
  outstanding instrumented dispatches finish. GPU system-scope atomic locking
  lives in the HIP helper because a GPU cannot use the CPU robust-mutex
  gateway. Requests have a five-second device deadline; timeout poisons the
  channel and future dispatches skip instrumentation. Array operations use
  retained, preallocated storage and no CPU map lock. This is a deliberate
  exception for the requested GPU RPC path, not permission to add polling,
  threads, or locks to ordinary CPU preload hooks or to change CUDA. The
  worker join still depends on OS scheduling and is not a hard real-time
  teardown guarantee. The maintainer confirmed this exception on 2026-12-05
  (see above).

- **2026-11-27: compile-time `noexcept` helper registration gate (`bpftime_helper_fn`), `-Werror=terminate` / `-Werror=exceptions` compiler flags, and minimal SHM allocation exception boundaries** (#1003) (DEPRECATED in part — superseded by the 2026-12-18 zero-exception redline #1281: global `-fno-exceptions` with explicit error-code returns now applies across `runtime/` and `attach/`, and only temporary narrow `catch (...)` guards around legacy Boost allocation calls remain).

  > 有没有过度设计? 能不能小一点
  >
  > 能不能尽可能减少 try { ... } catch?
  >
  > 是不是都要有 noexcept 的flag? 尽可能减少代码更改和减少 try cacth 和 throw

  - **Deprecation note (2026-12-18):** the 2026-12-18 redline (#1281) supersedes this entry's acceptance of `try/catch` error-handling boundaries and its decision not to enable global `-fno-exceptions` on `runtime/`: `runtime/` and `attach/` must now compile with zero C++ exceptions (`throw`, `<stdexcept>`, `try/catch`) and return explicit error codes or `nullptr`. The compile-time `bpftime_helper_fn` `noexcept` registration gate and the `-Werror=terminate` / `-Werror=exceptions` flags remain valid and complementary. The only residual `catch` blocks are temporary narrow guards around legacy `boost::interprocess` allocation calls, with no allocations or throwing logs inside, and they are removed together with `boost::interprocess`.
  The maintainer's words on #1003, as quoted in its reviews
  ([1](https://github.com/eunomia-bpf/bpftime/pull/1003#pullrequestreview-6088419441),
  [2](https://github.com/eunomia-bpf/bpftime/pull/1003#pullrequestreview-6088768620),
  [3](https://github.com/eunomia-bpf/bpftime/pull/1003#pullrequestreview-6089577101)).

  uBPF and LLVM JIT machine-code frames carry no DWARF `.eh_frame` unwind
  tables, so any C++ exception escaping a BPF helper terminates the host
  process (`std::terminate()`). Global `-fno-exceptions` is not enabled on
  `runtime/` because `boost::interprocess::managed_shared_memory`
  (`BOOST_NO_EXCEPTIONS`) turns `bad_alloc` into `[[noreturn]]
  boost::throw_exception`, aborting the host instead of returning `-ENOMEM`.
  Instead: (1) all BPF helper registrations (`bpftime_helper_info::fn` and
  `ebpf_helper_register_callback`) use `bpftime::bpftime_helper_fn`
  (`attach/base_attach_impl/base_attach_impl.hpp`), requiring `noexcept` on
  every helper and rejecting non-`noexcept` pointers and raw `void *` casts
  at compile time; (2) `cmake/CompilerWarnings.cmake` enables
  `-Werror=terminate` (GCC) and `-Werror=exceptions` (Clang) so throwing
  inside a `noexcept` function is a compile error; (3) runtime `throw`
  statements on execution paths (`bpftime_set_retval`,
  `bpftime_override_return`, and `bpftime_prog::bpftime_prog_exec` CUDA
  check) are replaced with error returns, and `try/catch` is placed strictly
  at actual throwing boundaries (`bpftime_perf_event_output`, external
  `ufunc` calls, and the helpers' access to the weak
  `get_global_attach_ctx` fallback, which keeps throwing and
  constructs no attach context).

- **2026-11-27: non-blocking `dlopen()` retry and `L3` lock callsites for unmapped uprobes** (#970).

  > 测试过了 pytorch 的 cache allocatpr 能 work? 去测一下, 可以的话就这样 pr
  >
  > 帮忙修掉

  When a Frida uprobe target DSO is not mapped at startup (`-ENOENT`),
  `bpf_attach_ctx` sets an atomic `has_pending_uprobes` flag and retries
  pending uprobe links on outermost successful non-`RTLD_NOLOAD` host
  `dlopen()` calls in the initialized PID, clearing `has_pending_uprobes`
  once no unmapped uprobe links remain so steady-state `dlopen()` returns
  before taking any lock or opening any lock file. While
  `has_pending_uprobes` is set, the `dlopen()` path uses three non-blocking
  `L3` lock callsites: (1) `detach_mutex` (`std::try_to_lock`) to avoid
  racing session teardown; (2) shared `shm_lifecycle_lock`
  (`LOCK_SH | LOCK_NB`) so `dlopen()` never scans SHM across concurrent
  `syscall-server` segment recreation or final unlink; and (3) `ctx_mutex`
  (`std::try_to_lock`) to serialize `bpf_attach_ctx` state without blocking
  the host loader.

- **2026-11-26: one-time `/proc/self/ns/pid` `stat` in `bpf_get_ns_current_pid_tgid` with failure sentinel** (#996).

  > stat每次调用都会重试失败的操作stat。例如，如果在一个没有 `setup` 的沙箱环境中调用失败/proc，bpftime_cached_pidns_ino则 `setup` 保持为 0，并且之后的每次调用都会stat在返回之前再次发出-EINVAL`setup`。这会导致每次辅助函数调用都执行一次系统调用。可以缓存失败信息，例如通过存储一个哨兵 inode，这样后续调用-EINVAL就不会执行系统调用。做一下，然后可以

  `bpf_get_ns_current_pid_tgid` may issue a single `stat("/proc/self/ns/pid")`
  per process (and after `fork()`) on its first call, caching
  `(st_dev, st_ino)` on success and a sentinel inode (`UINT64_MAX`) on
  failure while preserving `errno`, so steady-state calls and sandboxes
  without `/proc` issue zero syscalls.

- **2026-11-26: compile-time shared-memory type gate and split series for per-process handle tables** (#959, #987).

  > 创建进程局部引用 这个事情 在 bpftime 里面要不要规定一下? 是不是很多问题来源于?
  >
  > 有没有办法用类型阻止这个事情发生? 说说完整的设计, 去把 959 扩展一下, 变成一个完整的修复, 并且检查所有的 PR 里面有没有
  >
  > 这个会违规引入 syscall 或者说之类的吗? ring buffer 我们会把 906 完全 revert
  >
  > 扩展 #959 的实现范围更收敛：新增单头文件 runtime/include/bpftime_shm_safe.hpp（shm_safe_type<T>、shm_construct、shm_init_ctx、零 syscall 的 .bss process_local_cache），同步更新 DECISIONS.md 与 AGENTS.md；去掉 7 个 SHM map 类的 virtual 析构；将 array_map_kernel_user、array_map_kernel_gpu、hash_map_kernel_user、percpu_array_map_kernel_user、perf_event_array_kernel_user、nv_gpu_shared_array_map 中的 map_fd / pfd / mmap_ptr / CUcontext / CUstream 全部迁出 SHM 到 .bss 局部表（完全不碰 ringbuf_map.*）；对外部 PR #328（SHM args.uprobe_multi 残留用户态指针）、#661（QNX tid 缺 atfork 重置）、#703（shm_lifecycle_lock 含 sleep_for 轮询）仅提交英文技术 Review 意见。去做
  >
  > bpftime SHM 编译期类型安全 PR（已创建并 CI 全绿） 过大了? 过度设计? 你也看看 commet
  >
  > 去修, 你来修

  Objects placed in `boost::interprocess::managed_shared_memory` go through
  `bpftime::shm_construct` / `bpftime::shm_find_or_construct`
  (`runtime/include/bpftime_shm_safe.hpp`), where `shm_safe_type<T>` enforces
  at compile time: no `virtual` functions/destructors or `vptr`, no
  raw/member pointers (`mmap` addresses, `CUcontext`/`CUstream` handles, host
  strings), no C++ references, and no process-local STL heap containers or
  `std::mutex`; SHM constructors take a non-copyable `shm_init_ctx` instead of
  storing `managed_shared_memory &`. Plain `int` OS file descriptors
  (`map_fd`, `pfd`) are forbidden in SHM by review rule. Per
  single-responsibility and anti-over-engineering rules, the work lands as a
  3-PR series without speculative metaprogramming or open-addressed hash
  tables: (a) `#987` for the minimal compile-time gate, `shm_init_ctx`,
  removal of the 7 `virtual` map destructors, and `uintptr_t` CUDA response
  layout; (b) CPU kernel-user maps moved to a load-time-`pthread_atfork`,
  O(1) direct-indexed `.bss` slot table; (c) GPU/CUDA maps and
  `bpf_attach_ctx_cuda` separated for GPU CI.

- **2026-11-26: single-file SHM lock gateway (`runtime/include/robust_shm_mutex.hpp`), no global lock on per-CPU or primary hash/array/bloom maps, explicit L0–L3 lock inventory, and mandatory approval for any lock change** (#958, #988, #990) (DEPRECATED in part — superseded by the 2026-12-18 concurrency redlines #1282/#1283: the L2 poison-on-death layer and the L3 ad-hoc process-local `std::mutex` layer are retired, while the single-file gateway, no-global-`map_lock` rule, L0 lock-free inventory, and approval gate remain in force).

  > 我们要确保仓库里面加任何锁都需要有明确的原因记录和批准流程, 不然一直出错?
  >
  > 我们是不是锁需要有明确的分层, 半年前的基础上增量改进?
  >
  > 整体代码需要增加多少? 100 行以内, 包含测试搞定? 都放在一个文件里面, 禁止在这个文件之外加锁?
  >
  > 按你说的去都改掉. 批准把 PERCPU_HASH 统一收敛到 bpftime_hash_map 的预分配定长槽位数组上（净删掉 per_cpu_hash_map 里的 Boost 哈希表与 key_template. 就在这个 PR 里面改; 文档的也要改, per cpu 这种都不要全局锁

  - **Deprecation note (2026-12-18):** two parts of this inventory are superseded by the 2026-12-18 redlines (#1282, #1283). (a) The **L2 poison-on-death** layer: every cross-process lock must now be lock-free or a self-healing `robust_shm_recovering_mutex` with zero lock poisoning; the hash stripes, `LRU_HASH`, `LPM_TRIE`, and `HASH_OF_MAPS` listed here have already moved off `bpf_map_handler::map_lock` through #1020, #1136 and the entries above, `STACK_TRACE` has moved to a fully lock-free preallocated slot pool through #1135, and the remaining tainting sites (`QUEUE`/`STACK` on `map_lock`, consumer-only `software_perf_event_data::resize_lock`) are tracked legacy migrations to preallocated crash-safe layouts. (b) The **L3** process-local `std::mutex` layer is legacy-only: no new ad-hoc `std::mutex` may be added in `runtime/`. The single-lock-file gateway, the ban on a global `map_lock` for per-CPU and primary maps, the L0 lock-free/atomic inventory, and the explicit reason-and-approval gate remain binding.
  1. **Single lock file (`runtime/include/robust_shm_mutex.hpp`):** all host
     cross-process shared-memory lock primitives, RAII guards,
     blocking-vs-`trylock` dispatch (`with_robust_shm_lock`), and skip
     counters live exclusively in `runtime/include/robust_shm_mutex.hpp`
     (GPU/PTX device-side spinlocks such as `__bpftime_comm_lock` in
     `attach/nv_attach_impl/trampoline/` are out of scope). Defining or
     calling raw host cross-process locks (`pthread_mutex_*`,
     `pthread_spin_*`, `boost::interprocess::interprocess_*mutex`, custom
     spinlocks) or bespoke lock-policy wrappers outside
     `runtime/include/robust_shm_mutex.hpp` is forbidden.
  2. **No global `map_lock` on per-CPU maps, fixed-slot/atomic maps, or `HASH` / `PERCPU_HASH`:** `PERCPU_ARRAY`, `PERCPU_HASH`, `ARRAY`, `PROG_ARRAY`,
     `PERF_EVENT_ARRAY`, `BLOOM_FILTER`, `RINGBUF`, and `HASH` must all keep
     `should_lock = false`. `PERCPU_HASH` shares `bpftime_hash_map`'s
     preallocated fixed-slot array (with Boost `unordered_map` and
     `key_templates` removed) so `lookup` and per-CPU in-place updates are
     lock-free and Four-Zeros-compliant.
  3. **Approved L0–L3 lock layering inventory:**
     - **L0 (lock-free atomics / fixed arrays / seqlock):** `epoch_state`
       seqlock, `atomic_pid_set`, `ARRAY`, `PERCPU_ARRAY`, `PROG_ARRAY`,
       `PERF_EVENT_ARRAY`, `BLOOM_FILTER`, `RINGBUF` consumer & submit paths,
       `HASH` & `PERCPU_HASH` `lookup` / iteration / per-CPU slice updates,
       `STACK_TRACE` lock-free slot pool (#1135), and `software_perf_event_data` steady-state TLS shard cache;
     - **L1 (short pointer-free SHM mutual exclusion via `robust_shm_mutex::lock_and_recover`):** `bpftime_shm::cpu_exec_locks` and
       `ringbuf::reserve_lock`;
     - **L2 (poison-on-death `robust_shm_mutex` via `with_robust_shm_lock` — `try_lock` on `LD_PRELOAD` helper hot paths, blocking `lock` on control-plane/consumer paths):** `bpftime_hash_map` 64 sharded write stripes
       (`HASH` / `PERCPU_HASH` `update` & `delete`),
       `bpf_map_handler::map_lock` (`LRU_HASH`, `LPM_TRIE`, `QUEUE`,
       `STACK`, `HASH_OF_MAPS`), and cold-start
       `software_perf_event_data::shard_lock`;
     - **L3 (control-plane / process-local):** `shm_lifecycle_lock`
       (`flock` around `/dev/shm` create/destroy) and process-local
       `std::mutex` (`ctx_mutex`, `g_cuda_watcher_mutex`, GDRCopy mapping
       state). On Linux, `leave_shm` in `runtime/src/handler/table.rs`
       tries the same lifecycle lock with `TRY_EXCLUSIVE` on last server
       or client exit (#701). Rechecking live PIDs and the mapped inode
       under the lock prevents unlinking a replacement during restart.
       Exit skips cleanup on contention so destructors never wait.
  4. **Explicit reason & approval gate:** adding any new lock, adding a new
     lock callsite outside the inventory above, or changing an existing
     lock's layer, granularity, or recovery policy requires an explicit reason
     recorded in `DECISIONS.md` and prior maintainer approval before merge.

- **2026-11-26: forbid speculative lifecycle/GC state machines, test-only control-plane/IPC backdoors, and parallel rewrites of idempotent paths; close `#971` into minimal `#970`** (#970, #971).

  > #971 里手搓的 30 行运行期反向卸载 GC、70 行 live_uprobe_targets std::set（每次有待挂项都做堆分配）、以及默认根本不开的 UNIX Socket IPC "reconcile" 命令协议，全都可以直接删掉。如何避免这些再发生? 我们是不是要有 rule / desicision 阻止这个. 去合并并且压缩, 关掉 971

  Three forms of speculative bloat are banned across the codebase and treated
  as `over-engineering` in review:
  1. **No unrequested symmetric teardown/GC or hypothetical edge-case state machines** without a real production caller or reproduced failure (e.g.
     `#971`'s runtime SHM link-deletion teardown pass on host `dlopen()` and
     its heap-allocating `live_uprobe_targets` `std::set` for duplicate
     same-offset links);
  2. **No control-plane/IPC commands, flags, or hooks added solely to drive tests** when unused in default production modes (e.g. `#971`'s UNIX socket
     `"reconcile"` command while `BPFTIME_ENABLE_AGENT_IPC` defaults to off
     under bare `LD_PRELOAD`);
  3. **No parallel `reconcile_*` / `refresh_*` rewrites when an existing path is already idempotent** (e.g.
     `bpf_attach_ctx::instantiate_handler_at()` already skips
     `instantiated_handlers.contains(id)` in `O(1)`, so `dlopen()` retry
     wraps it thinly instead of duplicating a 130-line state machine).
  `#971` is closed, and only the minimal non-blocking `dlopen()` retry of
  unattached `-ENOENT` uprobes is folded into `#970` alongside skipping
  `gum_module_load()` on Linux.

- **2026-11-26: the other hot-path items of the entry from #977 are approved** (#977, #979).

  > 无原话支持的豁免 是什么? 我应该支持, 你觉得合理吗
  >
  > 明确记住, 全部同意

  These four, listed there without the maintainer's words, now stand:
  1. `process_vm_writev` on every `bpf_probe_write_user` in the default build
     (`ENABLE_PROBE_WRITE_CHECK` defaults to `ON`);
  2. one-time identity caching: `SYS_gettid` once per thread into TLS and
     `readlink("/proc/self/exe")` once per process, results cached, host
     `errno` preserved;
  3. vDSO `clock_gettime` (`bpf_ktime_get_ns` and the other time helpers),
     including its fallback to a real syscall on clock sources the vDSO does
     not serve;
  4. no `static` heap-owning C++ containers in injected code, since their
     `__cxa_atexit` destructors run at `exit()` while other threads may still
     use them.

- **2026-11-26: `process_vm_readv` for probe reads in the default build is allowed** (#977, #979).

  > 默认构建每次 probe read 都会调用它 没问题

  `ENABLE_PROBE_READ_CHECK` defaults to `ON`
  (`cmake/StandardSettings.cmake`), so in a default build
  `bpf_probe_read*` reaches `process_vm_readv`: inside an attach event once
  per miss of the per-thread 128-byte read-ahead window
  (`PROBE_READ_AHEAD_CAP` in `runtime/src/bpf_helper.cpp`), outside an event
  once per read. That call is an approved hot-path syscall; it replaces the
  "opt-in ... explicitly enabled" wording of item 2 in the entry below for
  `process_vm_readv`.

- **2026-11-26: zero active syscalls on `LD_PRELOAD` hot paths ("Four Zeros"); revert `#906` ringbuf eventfd** (#906, #946).

  > 我们是不是也要要求热路径没有 syscall? 之前 ring buf 不是 event fd 的时候好像没很多 bug?
  >
  > 我们现在崩溃是崩溃业务进程还是 collector? collector 问题不大
  >
  > 热路径零主动 syscall：除跨进程 PTHREAD_MUTEX_ROBUST 极少数发生真实锁竞争/死锁恢复时进入内核 futex 外，热路径严禁任何 write / read / socket / connect / recvmsg / open / mmap 系统调用（既防耗时与阻塞，也防 syscall_trace/seccomp 递归重入和沙箱拦截）。
  >
  > 开 PR reviert 906, 一字不差回复原本的, 确保原本的没 bug 并且能 work, 要真实测试 [workload]; 并且把我的这个话写进去, 除非特批的不然.
  >
  > 906 相关的别的 PR 可以关闭了. 顺便也看看我们还有没有别的一些, 比如说同一时间或者最近引入的类似的问题, 修改了原本能 work 的机制没有充分讨论并且违规

  Injected `LD_PRELOAD` hot paths (uprobe/uretprobe/syscall callbacks, BPF
  helpers, ringbuf/map reserve/submit/lookup/update, constructor early-exit
  and process-exit paths) must issue **zero active syscalls** (`write`,
  `read`, `socket`, `connect`, `sendmsg`, `recvmsg`, `open`, `mmap`,
  `eventfd`, etc.), preserve host `errno`, and never hold `static` C++ heap
  containers whose `__cxa_atexit` destructors race background threads at
  `exit(0)`. Collector / `syscall-server` consumer wait paths are out of
  scope. Explicit maintainer-approved exemptions on hot paths are strictly
  limited to:
  1. Linux kernel `futex` inside `PTHREAD_MUTEX_ROBUST` only on actual
     cross-process contention or `EOWNERDEAD` dead-owner recovery
     (uncontended path is pure userspace atomic CAS);
  2. `process_vm_readv` / `process_vm_writev` when opt-in fault-checked
     `bpf_probe_read*` / `bpf_probe_write_user`
     (`ENABLE_PROBE_READ_CHECK`) is explicitly enabled;
  3. One-time cold-start per-thread / per-process identity cache
     initialization into TLS or `constinit` `.bss` (`SYS_gettid`,
     `readlink("/proc/self/exe")`), never on steady-state events;
  4. Userspace vDSO `clock_gettime` (`bpf_ktime_get_ns`).
  Any other hot-path syscall requires explicit prior maintainer approval
  recorded here. `#906` (`cb271dde`) and `#946` (`e368a0f2`) are reverted
  verbatim back to pure shared-memory ringbuf submission.

- **2026-11-26: safety rules for the `LD_PRELOAD` agent** (#948, #951) (DEPRECATED in part — superseded by the 2026-12-18 zero-exception redline #1281: the catch-all-exceptions rule below is replaced by `-fno-exceptions` and explicit error-code returns; the lock, thread, waiting, and signal rules remain in force).

  > 大概就是我觉得 LD PRELOAD 里面有一些安全原则最好要遵守, 比如说 lock 必须只有有限的, fork 安全的 lock 机制; 不要任何可能会抛出错误或者导致宿主停下来的情况; 不要任何后台线程, 不要任何等待或者 block; 不要任何信号机制 这些也要记录进去
  >
  > syscall server 没关系; 记录我的原话
  >
  > 锁： 只允许两类：
  >
  > * 无锁原子操作或固定数组；
  > * 跨进程用 glibc robust mutex（11-25 已决定）。关键一点：mutex 被别人持有时 lock() 本身就会阻塞，robust 只管持有者死掉的情况；持有者被 SIGSTOP 或调试器停住时，所有进程都会一直等。所以热路径上应该用 trylock，拿不到就跳过这次事件并计数，不等待。这样第 1 条和第 4 条才不打架。不让宿主出错或停下： 所有 hook 入口和 `extern "C"` 边界都要捕获所有异常；注入代码里不出现 `abort`、`exit`、`assert`、`std::terminate`。这条和 CLAUDE.md 现有的第 1 条不变量一致，只是说得更死。
  >
  > 后台线程可以在编译 flag 里面可选不等待、不阻塞： bpftime 自己不 sleep、不轮询、不 join、不 waitpid，也不用阻塞式的锁。唯一例外是宿主自己发起的阻塞调用：syscall server 模拟的 epoll_wait、read，只能按宿主要求的时长等，否则 syscall 模拟就坏了。不用信号： 不安装或替换信号处理函数，不发信号，不改信号掩码。用 `kill(pid, 0)` 只是探测进程是否存活，不算。
  >
  > * 冲突： 没有 Frida 的架构靠 trap 后端（SIGTRAP），这条一定下，trap 后端单独定为例外

  - **Deprecation note (2026-12-18):** the 2026-12-18 redline (#1281) supersedes the **Errors** rule below that every hook entry and `extern "C"` boundary catch all exceptions: `runtime/` and `attach/` now target zero C++ exceptions with `-fno-exceptions` and explicit error codes, and the only residual `catch` blocks are temporary narrow guards around legacy Boost allocation calls, removed together with `boost::interprocess`. The bans on `abort`/`exit`/`assert`/`std::terminate`, background threads, blocking and waits, and signal-handler replacement, plus the hot-path `trylock` rule, remain in force and are reinforced by the 2026-12-18 redlines.
  The syscall server is out of scope.
  - **Locks:** only lock-free atomics or fixed arrays, and glibc robust
    mutexes across processes. On hot paths take them with `trylock`; if the
    lock is held, skip the event and count it, never wait. (`lock()` blocks
    while a live holder runs, and forever if the holder is stopped by
    `SIGSTOP` or a debugger.)
  - **Errors:** every hook entry and `extern "C"` boundary catches all
    exceptions; injected code contains no `abort`, `exit`, `assert` or
    `std::terminate`.
  - **Threads:** a background thread exists only as an optional compile-time
    flag.
  - **Waiting:** bpftime's own code never sleeps, polls, joins, calls
    `waitpid` or takes a blocking lock. The only waits allowed are blocking
    calls the host itself makes, such as the syscall server's emulated
    `epoll_wait` or `read`, and those last only as long as the host asked.
  - **Signals:** no installing or replacing signal handlers, no sending
    signals, no changing signal masks; a `kill(pid, 0)` liveness probe does
    not count. Exception: the trap uprobe backend (`SIGTRAP`), used where
    Frida is unavailable.

- **2026-11-26: decisions are recorded in a dedicated file with verbatim quotes** (#948, #950; prior-agreement gate removed 2026-12-20).

  > Maintainer decisions 单独一个文件是不是更好? 你看看? 要记录原话

  Maintainer decisions live in `DECISIONS.md` with verbatim human quotes first. The earlier numbered "new mechanisms / >100 lines must be agreed on before writing code" text was removed on 2026-12-20 because it was not the maintainer's verbatim words; do not ask or block implementation on pre-approval; merging a new mechanism still requires maintainer agreement.

- **2026-11-26: the `LD_PRELOAD` agent runs no background thread and never blocks or waits** (#927, #935).

  > 删掉 auto-refresh 线程是必须删掉的, 不能后台线程, 不能任何 block 和等待再 shim

- **2026-11-25: cross-process shared-memory locks are glibc robust mutexes** (`PTHREAD_PROCESS_SHARED | PTHREAD_MUTEX_ROBUST`; #922, #923, #929).

  > 如果能接受每次多 13 ns 左右、竞争时慢 1.4–1.7 倍，就保留 glibc robust mutex，可靠性由内核保证。

  The cost, about +13–15 ns per uncontended lock and 1.4–1.7x under
  contention, is accepted. #940 departs from this; see #948.

- **2026-11-25: every pull request carries a benchmark and a performance impact analysis** (#934).

  > 以后要求规定一下 bpftime 所有都要带 benchmark 和性能影响分析? 是不是在 PR template 里面说?

- **2026-12-20: hard redlines for formatting, host safety and decision preservation**.

  > 禁止skip fmt
  >
  > 还有一条红线，禁止阻塞任何宿主操作
  >
  > 每一个 pr 只做一个事情
  >
  > 头文件应该尽可能不要 cpp 的。其他部分能删掉也应该删掉，而不是只是移除去
  >
  > 另外，审核有没有我的 decisiton 被改掉了？

  - Never skip formatting; never block any host operation; each PR does one thing.
  - Avoid C++ headers wherever possible; delete removable code rather than merely relocating it.
  - Measure code-size reduction on standard formatted code, using both byte size and line count; never use `#[rustfmt::skip]`, ultra-long minified lines, or deletion of real documentation/comments to claim reductions.
  - No PR or automated edit may delete, weaken, or rewrite an existing maintainer decision or verbatim quote in `DECISIONS.md`; record new decisions by appending entries and review for preservation of the existing record.

- **2026-12-22: replace SHM timedlock and blocking waits with bounded `pthread_mutex_trylock` (#1798)**.

  > 不要 timelock 也不要 block 的 mutext，都是 pthread_mutex_trylock，最多 blocking retry 16 次可以吗，到底啥时候有 blocking
  >
  > syscall-server 本身可以有界retry 你觉得咋样，或者允许传入 retry 次数，小于 256？
  >
  > 就统一砍掉 timedlock 和阻塞锁，全部走 pthread_mutex_trylock + 默认 retry 16 次

  - Supersedes the 100 ms `pthread_mutex_timedlock` / Darwin `sched_yield` deadline in #1589.
  - Every SHM mutex acquisition in `runtime/src/sys/lock.rs` uses `pthread_mutex_trylock` on `PTHREAD_PROCESS_SHARED | PTHREAD_MUTEX_ROBUST` with `EOWNERDEAD` recovery via `pthread_mutex_consistent` and zero poisoning.
  - `runtime/src/shm/lock.rs` (`#![forbid(unsafe_code)]`) enforces bounded retries via `u8` (1–255 attempts, default 16); missed acquisitions skip and increment `SHM_TRYLOCK_SKIPS` without blocking.

- **2026-12-25: fold `tools/object/`, `attach/simple_attach_impl/`, and `vm/compat/` into their callers and owning headers (#1956)**.

  > 把 bug 和压缩拆分开

  - Supersedes the 2026-12-19 `#1405` placement entry keeping `tools/object/` and the `bpftime-object` crate: its sole callers (`example/attach_implementation/controller/controller.cpp` and `example/attach_implementation/benchmark/ebpf_controller/controller.cpp`) now call libbpf (`bpf_object__open`, `bpf_object__next_program`, `bpf_program__insns`, `bpf_program__insn_cnt`, `bpf_object__close`) directly, removing the `bpftime-object` workspace member, `Cargo.lock` entry, and `cargo rustc --emit=obj` step.
  - Folds `attach/simple_attach_impl/include/simple_attach.h` into `runtime/include/bpftime_attach_ops.h` and `vm/compat/include/ebpf_inst.h` into `vm/vm-core/include/ebpf-vm.h`.
  - `attach/rocm_attach_impl/{CMakeLists.txt,rocm_probe.hpp}` updates only the include directory and header name (`<ebpf_inst.h>` to `<ebpf-vm.h>`), keeping ROCm behavior and targets functionally intact.
- **2026-12-25: forbid exit-time SHM unlink and delete `/tmp/bpftime-shm-*.lock` lifecycle lock files**.

  > 非常建议把 agent 禁止自 unlink 写死（架构边界更干净，1 行生效）；如果要再删 leave_shm 里整段退出 flock+unlink（~15 行）立刻去, 写进 decision.
  >
  > /tmp/bpftime-shm-*.lock 不需要, rename 也不需要, 把类似的一大串东西都删掉. 必须 runtime 也要确保不会创建别的文件, 只是 open shm, close shm? 去做, 大幅度的减少代码, 越多越发

  - Neither `agent` nor `syscall-server` unlinks `/dev/shm/<name>` on process exit; `leave_shm` only removes the exiting process's own PID slot (zero `SeqCst` fence, zero `h.idle()` scan, zero `flock`, zero `unlink`).
  - `/tmp/bpftime-shm-*.lock`, `FileLock`, `lifecycle_lock`, `with_shm_lock`, and `rename()` are removed; `runtime/` creates no files other than `/dev/shm/<name>` (open/close SHM only).
  - SHM cleanup happens only at the next `syscall-server` startup (`open_server_shm` resets an idle managed segment via `O_CREAT | O_EXCL`) or via explicit `bpftime remove` (`bpftime_remove_global_shm`).
  - Supersedes the lifecycle file-lock and exit-time `TRY_EXCLUSIVE` unlink decisions in #597, #639, #935, #1950, and the 2026-11-26 L0–L3 lock inventory above (all preserved verbatim).

- **2026-12-26: delete in-process agent IPC socket/thread, `dlopen` symbol interposition, and multithreaded runtime `setenv` (#1967)**.

  > 合并一个个小 PR，每个小 PR 如果真减少了机制，那也不用在于说一定要达到 200 行的净减少，总之这个机制必须删掉。
  >
  > 但是如果不要再减少了，PR 必须一定是净减少，可以不是 200 行，但也必须减少。
  >
  > 禁止任何中转

  - Supersedes the opt-in `BPFTIME_ENABLE_AGENT_IPC` socket/thread entries (`DECISIONS.md` macOS preload constructor / `refresh_attach_session` agent IPC `refresh`) and the `#970` `dlopen` symbol-interposition retry mechanism (all prior entries preserved verbatim above).
  - `agent/src/ipc.rs` (`pthread_create` listener thread, abstract Unix socket `bpftime-agent-<pid>`, `pthread_atfork` teardown, and `BPFTIME_ENABLE_AGENT_IPC` / `enable_agent_ipc`) is deleted; external `bpftime detach` and `bpftime trace` refresh/detach invoke `bpftime_agent_control` through the external injector bootstrap (`tools/cli/bootstrap/lib.rs`) with zero background threads in target processes.
  - `agent/src/dlopen.rs` and the exported `dlopen` symbol in `agent/agent.version` are deleted; deferred-library uprobe attachment hooks native `dlopen` return via the registered uprobe backend only when uninstantiated handlers remain (`failed > 0`), and disarms it on detach.
  - Multithreaded runtime `setenv` / `env::set_var` mutations are removed: detected CUDA SM architecture caches in `OnceLock<String>`, late-PTX overrides pass directly in-process via `bpftime_nv_attach_impl::set_late_ptx()`, and `setenv("BPFTIME_USED", "1", 0)` runs only during single-threaded `LD_PRELOAD` startup.
  - When the CLI launches a target via `bpftime start` on Linux (and only `bpftime start`, never bare `LD_PRELOAD` or `bpftime attach` targets), `tools/cli/src/ffi.rs::spawn_setup` calls `prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY)` before `exec` so same-UID `bpftime detach` (including child helpers such as `trap-uprobe-bench`) works under Yama `ptrace_scope = 1` without a background IPC thread; `agent/src/loader.rs::update_session(None)` restores default Yama posture via `prctl(PR_SET_PTRACER, 0)` on explicit detach.
