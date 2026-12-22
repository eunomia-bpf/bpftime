# Host-side GPU map microbenchmarks

This directory contains **host-side** microbenchmarks for bpftime CUDA-backed maps.

## Prerequisites

- A working CUDA driver + toolkit (CUDA headers + `libcuda.so`)
- Build bpftime with CUDA attach enabled
- Optional (for GDRCopy speedup): install GDRCopy user library (`libgdrapi.so`) and load `gdrdrv` (creates `/dev/gdrdrv`)

## Build

Build the CUDA runtime first. Link the benchmarks to the same library that
owns the GPU map hooks and descriptor table. From the repository root, run

```bash
export BPFTIME_CUDA_ROOT=/usr/local/cuda
export BPFTIME_BUILD_DIR="$PWD/target"
make cuda
make -C benchmark gpu-host GPU_LDLIBS="$PWD/target/release/libbpftime_agent.so" \
  CXXFLAGS="-I$BPFTIME_CUDA_ROOT/include" LDFLAGS="-L$BPFTIME_CUDA_ROOT/lib64"
```

The Makefile places both binaries in `$(BPFTIME_BUILD_DIR)/benchmark/gpu/host`.
It defaults to the repository's `build` directory if the variable is unset.

## gpu_array_map_host_perf

Benchmarks `BPF_MAP_TYPE_GPU_ARRAY_MAP` (per-key bytes = `value_size`).

```bash
# baseline (cuMemcpyDtoH)
"$BPFTIME_BUILD_DIR/benchmark/gpu/host/gpu_array_map_host_perf" \
  --iters 50000 --max-entries 1024 --value-size 8 \
  --gdrcopy 0

# enable GDRCopy (hybrid policy)
"$BPFTIME_BUILD_DIR/benchmark/gpu/host/gpu_array_map_host_perf" \
  --iters 50000 --max-entries 1024 --value-size 8 \
  --gdrcopy 1 --gdrcopy-max-per-key-bytes 4096
```

## gpu_per_thread_array_map_host_perf

Benchmarks `BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP` (per-key bytes = `value_size * thread_count`).

```bash
# baseline (cuMemcpyDtoH)
"$BPFTIME_BUILD_DIR/benchmark/gpu/host/gpu_per_thread_array_map_host_perf" \
  --iters 50000 --max-entries 1024 --value-size 8 --thread-count 32 \
  --gdrcopy 0

# enable GDRCopy (hybrid policy)
"$BPFTIME_BUILD_DIR/benchmark/gpu/host/gpu_per_thread_array_map_host_perf" \
  --iters 50000 --max-entries 1024 --value-size 8 --thread-count 32 \
  --gdrcopy 1 --gdrcopy-max-per-key-bytes 4096
```

## Flags

- `--gdrcopy 0|1`: enable/disable GDRCopy attempts
- `--gdrcopy-max-per-key-bytes <N>`: skip GDRCopy when per-key bytes `> N` (use `0` to disable the threshold)

Notes:

- If GDRCopy isn’t available at runtime (missing `libgdrapi.so` or `/dev/gdrdrv`), bpftime automatically falls back to `cuMemcpyDtoH` and performance will match baseline.

## Comparing GPU array and per-thread GPU array host overhead

The repository includes a reproducible host-side comparison between:

- `gpu_array_map_host_perf` for `BPF_MAP_TYPE_GPU_ARRAY_MAP`
- `gpu_per_thread_array_map_host_perf` for `BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP`

This is useful for understanding the relative `update`/`lookup` cost of the
two host-side map implementations when normalized to equal effective bytes per
key. It does not directly isolate the runtime path named `shared_array_map`.

To keep the comparison meaningful, the two benchmarks are run with the same
effective bytes per key:

- plain GPU array map: `value_size = per_thread_value_size * thread_count`
- PERGPUTD array map: `value_size = per_thread_value_size`

The repository now includes a reproducible measurement script:

```bash
python3 benchmark/gpu/host/measure_gpu_array_vs_per_thread_overhead.py \
  --build-dir "$BPFTIME_BUILD_DIR" \
  --output benchmark/gpu/host/gpu_array_vs_per_thread_overhead_rtx5090.md
```

That script:

- runs a fixed matrix of thread counts (`32`, `128`, `256`, `1024`)
- compares update and lookup cost at equal per-key bytes
- assigns a unique `BPFTIME_GLOBAL_SHM_NAME` per run so repeated measurements do not collide
- emits a markdown report ready to check into the repo

An example report generated on an RTX 5090 is checked in at:

- `benchmark/gpu/host/gpu_array_vs_per_thread_overhead_rtx5090.md`
