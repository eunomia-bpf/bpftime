# per-thread-timing-dist - Per-Thread GPU Run-Time Distribution

## Overview

A kernel's total time tells you how long the slowest thread took, not how the
work was spread across threads. `per-thread-timing-dist` measures how long each
GPU thread spends inside a CUDA kernel. It prints the distribution of those
durations as a log2 histogram, together with the minimum, maximum and average
and the number of threads measured.

The demo kernel `timed_work_kernel` gives every thread `base_iters * ((id % 5) + 1)`
loop iterations, so its threads fall into five groups of increasing run time.
The histogram shows these as separate buckets.

## What This Tool Captures

- **Entry** (`kprobe/timed_work_kernel`): each thread computes its global id
  `blockIdx.x * blockDim.x + threadIdx.x` and stores `bpf_get_globaltimer()` in
  the `start_ts` hash map.
- **Exit** (`kretprobe/timed_work_kernel`): the thread looks up its start time
  and computes the duration in nanoseconds. It adds the duration to the
  `timing_dist` array, in the bucket `log2(duration)`, and updates
  `summary_map` (min, max, sum and count) with atomic operations.
- **Userspace** (`timing-dist`): every 2 seconds it reads both maps and prints
  the non-empty histogram buckets and the summary.

Durations are cumulative since the tool started; both maps are never reset.

## Building

```bash
# From bpftime root directory
make -C example/gpu/per-thread-timing-dist
```

This builds the loader `timing-dist` and the CUDA demo `timed_work_kernel`
(`nvcc -cudart shared`, so the agent can intercept the CUDA runtime).

Requirements:
- bpftime built with CUDA support (`-DBPFTIME_ENABLE_CUDA_ATTACH=1`)
- CUDA toolkit installed (`nvcc` in `PATH`)

## Running

### Terminal 1: Start the timing collector
```bash
BPFTIME_LOG_OUTPUT=console LD_PRELOAD=build/runtime/syscall-server/libbpftime-syscall-server.so \
  example/gpu/per-thread-timing-dist/timing-dist
```

### Terminal 2: Run the CUDA demo
```bash
BPFTIME_LOG_OUTPUT=console LD_PRELOAD=build/runtime/agent/libbpftime-agent.so \
  example/gpu/per-thread-timing-dist/timed_work_kernel
```

The demo launches 4 blocks of 64 threads (256 threads) once per second until
you stop it with Ctrl+C. To trace your own CUDA application, rename the probe
targets `kprobe/timed_work_kernel` and `kretprobe/timed_work_kernel` in
`timing-dist.bpf.c` to your kernel's symbol. Use the mangled name for a kernel
that is not `extern "C"`.

## Example Output

Every 2 seconds the collector prints a report in this format. The bucket
boundaries and counts depend on the GPU:

```
--- Timing Distribution ---
log2(nanoseconds):
  [<low>, <high>): <threads whose run time fell in this range>
  ...
Summary:
  Min: <ns> ns
  Max: <ns> ns
  Avg: <ns> ns
  Total threads: <threads measured since start>
```

Until a thread of `timed_work_kernel` has finished, the summary reads
`No timed_work_kernel thread has finished yet`. The GPU examples CI job runs
this example in the same two-process mode and waits for `Total threads:`.

## Code Structure

- **`timing-dist.bpf.c`**: eBPF entry/exit programs that run on the GPU and record per-thread durations
- **`timing-dist.c`**: Userspace loader that prints the histogram and summary
- **`timed_work_kernel.cu`**: CUDA demo whose threads do five different amounts of work

## Limitations

- `start_ts` holds 4096 entries. When more than 4096 threads are inside the
  kernel at once, the entry timestamps that do not fit are lost and those
  threads are not measured.
- The global thread id uses only the x dimension of the grid and block.
- The min/max compare-and-swap retry is bounded at 256 attempts, the demo's
  thread count.
