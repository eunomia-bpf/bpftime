# rocm-hash-map

Demonstrates CPU/GPU communication through a preallocated Hash. The GPU entry probe inserts the reply key and the return probe updates an existing value through a lookup pointer. Expect `ROUNDTRIP OK rounds=3`. For deletion and reinsertion, pass `hash-delete 20` to the loader and `1 20 1 100` to the victim.
Each probe runs in one active lane per wave. The victim checks its output
and reports `VICTIM OK`. The loader, BPF source and HIP victim reuse the
maintained implementations in `example/rocm-ebpf`.

Build bpftime as described in the [ROCm example](../../rocm-ebpf/README.md),
then build this directory with Make.

```sh
make CLANG=clang-20 ROCM_PATH=/opt/rocm/core-10.1 GPU_ARCH=gfx1201
```

From the repository root, set these variables in both terminals.

```sh
export BPFTIME_GLOBAL_SHM_NAME=bpftime-rocm-hash-map
export BPFTIME_VERIFIER_LEVEL=NO_VERIFY
```

In the first terminal, load the probe.

```sh
./build/tools/cli/bpftime --install-location "$PWD/build" load ./example/gpu/rocm-hash-map/rocm_ebpf
```

In the second terminal, launch the HIP victim.

```sh
./build/tools/cli/bpftime --install-location "$PWD/build" start --rocm ./example/gpu/rocm-hash-map/victim
```

For concurrent dispatches, pass `8 20 4` to the victim. Mailbox modes should
use `4 20 4 50` and twenty loader rounds. See the shared README for helper,
map lifetime and compiler recovery limits.
