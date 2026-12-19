# syscall_server.so

Use as a LD_PRELOAD to intercept bpf syscalls and mock them in userspace, or trace them and make kernel eBPF run with userspace eBPF.

## Run with userspace eBPF

The default behavior is to run with userspace eBPF. Using userspace eBPF means using userspace eBPF maps in shared memory, using userspace eBPF verifier and userspace eBPF runtime.

server

```sh
LD_PRELOAD=build/syscall-server/libbpftime-syscall-server.so example/malloc/malloc
```

client

```sh
LD_PRELOAD=build/runtime/agent/libbpftime-agent.so example/malloc/victim
```

## run with kernel

Set the environment variable `BPFTIME_RUN_WITH_KERNEL` to `true` to make the kernel eBPF run with userspace eBPF. This means using kernel eBPF maps instead of userspace eBPF maps, and using kernel eBPF verifier instead of userspace eBPF verifier.

```sh
BPFTIME_RUN_WITH_KERNEL=true
```

example start tracing:

```sh
SPDLOG_LEVEL=Debug BPFTIME_RUN_WITH_KERNEL=true LD_PRELOAD=build/syscall-server/libbpftime-syscall-server.so example/malloc/malloc
```

example run target program:

```sh
SPDLOG_LEVEL=Debug LD_PRELOAD=build/runtime/agent/libbpftime-agent.so example/malloc/victim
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

- `rootless::synthetic_tracepoint_id()` in
  `runtime/include/platform_utils.hpp` is the neutral single-source encoder
  (FNV-1a over the tracefs event path). It lives in a header shared through
  `runtime/include/`, so neither component needs an `attach/` dependency.
- The mock provider in `syscall_server_utils.cpp` first calls
  `rootless_synthetic_id_for_event()`, which only encodes
  `syscalls/sys_enter_*` / `syscalls/sys_exit_*`. When that returns 0 it
  falls back to `rootless::synthetic_tracepoint_id()` instead of letting the
  `openat` fail with `ENOENT`.
- The attach table in
  `attach/syscall_trace_attach_impl/src/syscall_table.cpp` builds its keys
  with the same `rootless::synthetic_tracepoint_id()`.

Any change to the id encoding MUST update both ends in the same change and
cover a rootless end-to-end attach for a non-syscall tracepoint; the
regression tests live in `runtime/unit-test/test_tracepoint_id.cpp` (#857).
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
`PERF_COUNT_SW_BPF_OUTPUT` (for example `PERF_COUNT_SW_DUMMY`).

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
- `BPFTIME_PERF_STACK_BYTES` sets the user stack copied with each sample
  (default 8192, clamped to 1024..65528) and `BPFTIME_PERF_RING_PAGES` the
  data pages of each thread's ring (default 16, rounded up to a power of two,
  at most 1024).
- The process must be allowed to open perf events on its targets
  (`kernel.perf_event_paranoid` <= 2 for user-only sampling of same-UID
  processes).

## Analysis attachment lifetime

Synthetic `sys_enter_bpf` / raw `sys_enter` attachments live in one flat
fixed-size 16-slot table (static `.bss` storage, no heap, no lock, no
environment variable). Each slot owns its JIT-compiled program, as a kernel
link owns its prog: closing the program fd does not stop the attachment.

- A lookup pins the slot (atomic `users` count) and rechecks the handle
  before running one terminating program, then releases the pin.
- `close()` first retires the handle, then drains pins before freeing the
  program and returning the slot to FREE. The drain has no timeout, matching
  the synchronous callback drain of kernel `bpf_link_release()`; a timeout
  could only free a running program (use-after-free) or leak the slot.
- The wait is bounded in fact by one terminating program run: the uBPF
  interpreter has a fixed instruction limit, the uBPF JIT accepts only
  forward-only programs (backward jumps use the bounded interpreter) and the
  LLVM JIT runs verifier-accepted programs.
- The only pins that can outlive a run belong to threads that do not survive
  `fork()`; a `pthread_atfork` child handler clears them.
