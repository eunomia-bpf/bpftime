# Trap uprobe benchmark

Build and run on Linux from the repository root.

```sh
make -C benchmark trap-uprobe
build/benchmark/trap-uprobe/trap-uprobe-bench 50000 4
```

The arguments select iterations per thread and thread count. The driver
collects several runs and writes `results.md`.

```sh
python3 benchmark/trap-uprobe/benchmark.py --iter 50000 --runs 5 --threads 4
```

The benchmark registers the trap backend after creating the attach
context. Each phase links a two-instruction eBPF program to the same target
at entry, return, or both. The benchmark checks that the entry instruction
changes on attach and is restored on detach. The baseline calls the target
without probes. Worker threads measure the combined case.
