# syscall_server.so

Use as a LD_PRELOAD to intercept bpf syscalls and mock them in userspace, or trace them and make kernel eBPF run with userspace eBPF.

The Linux preload library implements the syscall context in dependency-free
`no_std` Rust. The optional LLVM AOT compiler installs
`libbpftime-syscall-backends.so` beside `libbpftime-syscall-server.so`; keep
these files together when copying a build. The preload library opens the AOT
backend on first use, and a missing backend fails compilation. Verification
runs out of process through `bpftime verify --framed`, so the `bpftime` CLI
must be installed beside the preload library (or found via
`BPFTIME_CLI_PATH`).

Initialize `vm/llvm-jit` before enabling AOT. The default build leaves the
backend out of the workspace so it can build without the compiler submodule.
With `make release FEATURES=llvm-aot` the backend statically links the local
`llvmbpf-compiler` crate. At program load, the backend uses `libLLVM` in
process to emit a native ELF object alongside the original instructions.
Unsupported objects leave only the bytecode for uBPF.
See the [host loading contract](../vm/README.md#2-server-side-aot).

Run `make release` from the repository root for the examples below.
After `make install`, you can replace `$PWD/target/release` with
`$HOME/.bpftime` (the default installation directory).

## Run with userspace eBPF

The default behavior is to run with userspace eBPF. Using userspace eBPF means using userspace eBPF maps in shared memory, using userspace eBPF verifier and userspace eBPF runtime.

server

```sh
LD_PRELOAD="$PWD/target/release/libbpftime-syscall-server.so" example/malloc/malloc
```

client

```sh
LD_PRELOAD="$PWD/target/release/libbpftime-agent.so" example/malloc/victim
```

## run with kernel

Set the environment variable `BPFTIME_RUN_WITH_KERNEL` to `true` to make the kernel eBPF run with userspace eBPF. This means using kernel eBPF maps instead of userspace eBPF maps, and using kernel eBPF verifier instead of userspace eBPF verifier.

```sh
BPFTIME_RUN_WITH_KERNEL=true
```

In kernel mode, `BPFTIME_NOT_LOAD_PATTERN` matches the full program name
using a POSIX extended regular expression. Rewrite any ECMAScript-only
expressions before upgrading.

example start tracing:

```sh
SPDLOG_LEVEL=Debug BPFTIME_RUN_WITH_KERNEL=true LD_PRELOAD="$PWD/target/release/libbpftime-syscall-server.so" example/malloc/malloc
```

example run target program:

```sh
SPDLOG_LEVEL=Debug LD_PRELOAD="$PWD/target/release/libbpftime-agent.so" example/malloc/victim
```

## skip verification for some programs

```sh
BPFTIME_NOT_LOAD_PATTERN=.*
```

## Rootless synthetic tracepoint IDs: single source of truth

In rootless mode the tracefs event `id` files can be unreadable, so this
server mocks `.../events/<event>/id` while the attach side independently
builds its tracepoint id table. Both ends MUST derive ids from the same
source, otherwise a profiler's `perf_event_open(config=id)` cannot resolve
back to the mocked event and aborts during startup.

- The provider in `src/utils.rs` preserves real IDs, encodes raw and
  per-syscall events, and falls back to FNV-1a over the normalized tracefs
  path. Both tracing mounts produce the same ID. The attach side uses
  `read_id()` in `attach/syscall_trace_attach_impl/src/lib.rs`.

Any change to the id encoding MUST update both ends in the same change and
cover a rootless end-to-end attach for a non-syscall tracepoint; the
regression tests live in `syscall-server/test/test_tracepoint_id.cc` (#857).
Changing only one side silently turns the profiler startup into a fatal
failure.

### Probe event lists without tracefs

Userspace PMU probes do not register tracefs events. When native read-open of
`kprobe_events` or `uprobe_events` fails with ENOENT, EACCES or EPERM, the
synthetic filesystem serves an empty cached read-only list under both
`/sys/kernel/tracing` and `/sys/kernel/debug/tracing`. This lets loader cleanup
scan for stale events without requiring a mounted or privileged tracefs.
Readable native lists remain native. Write-capable opens and fopen modes keep
the native path; tracefs command registration/deletion is not emulated here.

## `SEC("perf_event")` programs: software CPU sampling

A loader that attaches a `SEC("perf_event")` program with
`bpf_program__attach_perf_event()` on a `PERF_TYPE_SOFTWARE` event with
`PERF_COUNT_SW_CPU_CLOCK` or `PERF_COUNT_SW_TASK_CLOCK` runs that program in
userspace, without root (#1126). Other perf event types and configs are not
sampled by bpftime and go to the kernel's `perf_event_open`: hardware events,
and every `PERF_TYPE_SOFTWARE` config other than these two and
`PERF_COUNT_SW_BPF_OUTPUT`. `PERF_COUNT_SW_DUMMY` tries the kernel first and
falls back to an empty eventfd ring only on userspace `EPERM`/`EACCES`.

- Sampling runs in the loader, the process that has
  `libbpftime-syscall-server.so` preloaded, not in the target. The loader opens
  unprivileged per-thread `perf_event_open(PERF_TYPE_SOFTWARE,
  exclude_kernel = 1)` events on the target's threads, reads the samples from
  their mmap rings and runs the program on each one with a
  `struct bpf_perf_event_data` context (user registers, `sample_period`).
- The target is the `pid` given to `perf_event_open`. With `pid = -1` it is
  every process of the loader's effective UID plus every process running the
  bpftime agent. Thread lists are refreshed about every 500 ms; above 64
  candidate threads, idle threads are skipped.
- Samples are drained while the loader waits in `epoll_wait` on a bpftime
  ring buffer or perf buffer, which is what `ring_buffer__poll()` and
  `perf_buffer__poll()` do. A loader that never polls one sees no samples.
- `sample_freq` and `sample_period` are passed through. With neither set the
  defaults are 20 Hz (`freq = 1`) or a 50 ms period.
- `BPFTIME_PERF_STACK_BYTES` sets the user stack limit per on-CPU sample
  (default 32768, clamped to 1024..65528). See the
  [reference](../usage.md#environment-variable-reference) for
  `BPFTIME_PERF_RING_PAGES` and mapping retries.
- The process must be allowed to open perf events on its targets
  (`kernel.perf_event_paranoid` <= 2 for user-only sampling of same-UID
  processes).
