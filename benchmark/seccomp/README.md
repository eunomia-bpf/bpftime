# Rootless seccomp epoll indefinite-wait micro-benchmark

Measures the cost of an intercepted **indefinite** `epoll_wait(2)` /
`epoll_pwait(2)` under `BPFTIME_GO_SECCOMP=1`, which the syscall server
serves in 1 ms slices with a zero-timeout `poll(2)` yield.

## What it measures

1. **Blocked-wait CPU %** — process CPU over a fixed window while every
   issued wait blocks (no epoll events are registered on the epoll fd).
2. **Wakeup latency** — time from an eventfd becoming readable until the
   blocked wait returns, sampled 200 times per run. The eventfd fd is not
   in the seccomp notify filter, so write/read cross natively.

All syscalls are issued as raw `SYS_*` instructions, so libc is bypassed and
every wait really traverses the seccomp filter and the user-notification path.

## Build

The target is intentionally dependency-free (glibc + pthread only):

```sh
gcc -O2 -Wall -Wextra -pthread benchmark/seccomp/epoll_indefinite_wait_bench.c \
    -o /tmp/epoll_indefinite_wait_bench
```

## Run

Against two builds of `libbpftime-syscall-server.so` (master baseline and the
PR under review), same machine, same arguments:

```sh
BPFTIME_GO_SECCOMP=1 \
BPFTIME_SHM_MEMORY_MB=2 \
BPFTIME_GLOBAL_SHM_NAME=bench_<tag> \
LD_PRELOAD=$PWD/<build>/runtime/syscall-server/libbpftime-syscall-server.so \
/tmp/epoll_indefinite_wait_bench 3000
```

The positional argument is the window length in seconds; repeat 3–5 times and
report mean ± sample standard deviation for both metrics. The program exits
non-zero on harness errors.

## Interpretation

- CPU should stay well under 1% of one core; a regression that adds work on
  the quiet-listener path shows up here directly.
- Latency is bounded below by the 1 ms slice granularity. The `poll(2)`
  peek makes the woken wait return within one slice instead of waiting out
  the remainder of a slice after the event arrives.

## Scope

This is a syscall-server consumer-path benchmark. The Four Zeros hot-path
rules explicitly exclude the syscall server wait path
(`DECISIONS.md`), so the extra `poll(2)` is not a shim-side syscall.
