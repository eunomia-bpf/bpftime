# OpenTelemetry eBPF Profiler on bpftime (Rootless Userspace)

Run the unmodified upstream [OpenTelemetry eBPF profiler](https://github.com/open-telemetry/opentelemetry-ebpf-profiler) at pinned release tag **`v0.0.202632`** (`af6a487f9f0f`) in Linux userspace on `bpftime`, as an unprivileged user with zero kernel eBPF capabilities. The run script exercises two workflows:

- **`--mode cpu`**: out-of-process On-CPU sampling of native C (DWARF unwinding) and Python 3 targets, with zero `LD_PRELOAD` on the targets.
- **`--mode probe`**: `malloc`/`free` uprobes attached inside a target through `libbpftime-agent.so`, exporting full call stacks.

## Architecture

```mermaid
flowchart LR
    subgraph Collector["otelcol-ebpf-profiler (v0.0.202632)"]
        Go["Go collector"]
        SS["libbpftime-syscall-server.so<br/>(BPFTIME_GO_SECCOMP=1)"]
        Go -- "bpf(2) / perf_event_open(2)<br/>via seccomp USER_NOTIF" --> SS
    end

    SS -- "CPU mode: per-thread perf_event_open<br/>(exclude_kernel=1)" --> CpuTarget["C & Python targets<br/>(zero LD_PRELOAD)"]
    SS -- "Probe mode: maps & links" --> SHM["Shared Memory"]
    SHM --> Agent["libbpftime-agent.so"]
    Agent --> ProbeTarget["C victim (malloc/free)"]
```

With `BPFTIME_GO_SECCOMP=1`, `libbpftime-syscall-server.so` installs a seccomp `USER_NOTIF` filter that emulates the collector's raw `bpf(2)` and `perf_event_open(2)` syscalls. CPU mode opens unprivileged per-thread software `perf_event` rings (`exclude_kernel=1`) on same-UID targets and runs the profiler's eBPF unwinder in userspace; probe mode publishes uprobe handlers that `libbpftime-agent.so` attaches in the target via Frida.

## Build (Pinned Tag `v0.0.202632`)

### 1. bpftime runtime libraries

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DBPFTIME_LLVM_JIT=OFF -DBPFTIME_ENABLE_CUDA_ATTACH=OFF -DBPFTIME_BUILD_WITH_LIBBPF=ON
cmake --build build --target bpftime-agent bpftime-syscall-server bpftime_text_segment_transformer -j"$(nproc)"
```

### 2. Dynamic upstream collector

Requires Go 1.25+ and Clang/LLVM 17. A dynamic ELF (`PT_INTERP`) is required so `LD_PRELOAD` runs on the unmodified upstream source:

```sh
git clone --depth 1 --branch v0.0.202632 \
  https://github.com/open-telemetry/opentelemetry-ebpf-profiler.git
cd opentelemetry-ebpf-profiler
make ebpf generate-collector
cd cmd/otelcol-ebpf-profiler
CGO_ENABLED=1 go build -tags "osusergo,netgo" \
  -ldflags "-linkmode=external" -o ../../otelcol-ebpf-profiler-dyn
readelf -l ../../otelcol-ebpf-profiler-dyn | grep INTERP
```

## Quick Start

From `example/otel-ebpf-profiler/`:

```sh
OTEL_COLLECTOR_BIN=/path/to/otelcol-ebpf-profiler-dyn ./scripts/run.sh --mode all
OTEL_COLLECTOR_BIN=/path/to/otelcol-ebpf-profiler-dyn ./scripts/run.sh --mode cpu
OTEL_COLLECTOR_BIN=/path/to/otelcol-ebpf-profiler-dyn ./scripts/run.sh --mode probe
```

Both modes run unprivileged and verify exported OpenTelemetry `Profiles` payloads before exiting `0`. Logs land in `.run-logs/<timestamp>/<mode>/`.

| Mode | Target `LD_PRELOAD` | Config | Verified checks |
| --- | --- | --- | --- |
| `cpu` | None | `config/otelcol-cpu.yaml` | Rootless seccomp active, `Attached tracer program`, `Profiles` with `cpu_victim` frames and all four symbolized Python frames (`py_hot_leaf`, `py_mid_compute`, `py_outer_dispatch`, `py_main`) |
| `probe` | `libbpftime-agent.so` | `config/otelcol.yaml` | Rootless seccomp active, `malloc`/`free` handlers on `libc.so.6`, `Attached probes`, agent attach banner, `Profiles` for `victim` |

## Requirements & Options

- **System**: Linux (`x86_64` or `aarch64`), unprivileged user. CPU mode requires `kernel.perf_event_paranoid <= 2` for per-thread `exclude_kernel=1` software `perf_event_open`.
  - Out-of-process symbolization of sibling processes (for example the Python target under `run.sh --mode cpu`) requires `kernel.yama.ptrace_scope=0`, so `process_vm_readv` can inspect non-descendant target processes.
- **Python**: standard dynamically linked system Python 3 (for example Debian/Ubuntu `/usr/bin/python3` or Conda Python).
- **Overrides**: `BUILD_DIR`, `RUN_SECONDS` (default `12`), `LOG_DIR`, `LIBC_PATH`, `PYTHON_BIN`, `BPFTIME_SHM_MEMORY_MB` (default `512`).
