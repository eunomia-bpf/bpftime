# bpf_performance on bpftime

[microsoft/bpf_performance](https://github.com/microsoft/bpf_performance) times
map, helper and tail-call programs with `BPF_PROG_TEST_RUN`. [run.py](run.py)
runs its Linux suite once on the kernel and once under
`LD_PRELOAD=libbpftime-syscall-server.so`, one runner process per test, and
prints one table with kernel ns/run, bpftime ns/run and the ratio. A test that
one side cannot load or run is listed as skipped with the runner's error.

Under bpftime the programs are loaded as `sockops` instead of the Linux
default XDP: the runner asks for `BPF_F_TEST_XDP_LIVE_FRAMES` on XDP programs,
and bpftime has no live-frame mode. The program bodies are the same.

The `Benchmarks` workflow runs it on every push to `master` and publishes the
table at
[benchmark/bpf_performance/results.html](https://eunomia-bpf.github.io/bpftime/benchmark/bpf_performance/results.html).

## Run it locally

Build bpftime (`build/runtime/syscall-server/libbpftime-syscall-server.so` and
`build/libbpf`), then build bpf_performance against bpftime's libbpf as the
`run bpf_performance` step of
[benchmarks.yml](../../.github/workflows/benchmarks.yml) does, and run:

```sh
sudo python3 benchmark/bpf_performance/run.py --kernel \
    --bin-dir /path/to/bpf_performance/build/bin \
    --syscall-server build/runtime/syscall-server/libbpftime-syscall-server.so
```

Without `--kernel` (or without root) only the bpftime column is filled.
`--filter` selects tests by a regular expression on their name.
