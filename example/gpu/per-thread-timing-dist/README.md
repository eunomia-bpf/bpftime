# per-thread-timing-dist

Measures per-thread CUDA kernel execution time using eBPF `kprobe`/`kretprobe`
probes and prints a cumulative log2 nanosecond histogram plus min/max/avg/count
summary, without modifying the traced program.

## Build

Requires bpftime built with `-DBPFTIME_ENABLE_CUDA_ATTACH=1` and `nvcc` in `PATH`:

```bash
make -C example/gpu/per-thread-timing-dist
```

## Run

Terminal 1 (collector):
```bash
BPFTIME_LOG_OUTPUT=console LD_PRELOAD=build/runtime/syscall-server/libbpftime-syscall-server.so \
  example/gpu/per-thread-timing-dist/timing-dist
```

Terminal 2 (demo workload, 4x64 threads with 5 work tiers):
```bash
BPFTIME_LOG_OUTPUT=console LD_PRELOAD=build/runtime/agent/libbpftime-agent.so \
  example/gpu/per-thread-timing-dist/timed_work_kernel
```

To trace another kernel, replace `timed_work_kernel` in `timing-dist.bpf.c`
with its symbol (mangled if not `extern "C"`).

## Output & Limitations

Every 2 seconds the collector prints non-empty `log2(nanoseconds)` buckets
(`[low, high): count`) and `Summary:` (`Min`, `Max`, `Avg`, `Total threads:`).
`start_ts` holds 4096 concurrent threads, thread id uses the x dimension only,
and min/max CAS retries are bounded at 256 attempts.
