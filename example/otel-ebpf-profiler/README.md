# OpenTelemetry eBPF profiler rootless userspace example

This example runs the unmodified upstream
[OpenTelemetry eBPF profiler](https://github.com/open-telemetry/opentelemetry-ebpf-profiler)
(a Go program built on `cilium/ebpf`) and drives its `malloc`/`free` uprobes
against a looping victim completely in userspace on top of bpftime — no `sudo`,
no kernel eBPF, and no `bpftime_daemon`.

## How the rootless seccomp mode works

The Go collector issues `bpf(2)` and `perf_event_open(2)` through raw syscall
instructions that bypass glibc. With `BPFTIME_GO_SECCOMP=1`,
`libbpftime-syscall-server.so` installs a seccomp `USER_NOTIF` filter from a
dynamic-loader constructor (covering the Go runtime entry point) and emulates
every captured call in userspace: synthetic `/proc/kallsyms` and tracefs event
IDs, the profiler's map types (including `PROG_ARRAY` tail calls and
`LPM_TRIE`), and `perf_event_open` uprobe/uretprobe links with `bpf_cookie`.
The collector and the victim open the same named shared-memory segment
(`BPFTIME_GLOBAL_SHM_NAME`); the victim's `libbpftime-agent.so` constructor
enumerates the published handlers and attaches the `malloc`/`free` uprobes
in-process with Frida. The profiler then receives samples with the victim's
call stacks and exports them through its debug exporter.

## Prerequisites

Build the bpftime runtime libraries from the repository root (the LLVM JIT is
not required; the uBPF interpreter is enough):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build --target bpftime-agent bpftime-syscall-server -j"$(nproc)"
```

Build the tested upstream profiler revision from a `git clone` (Go 1.25 and
LLVM 17 are required):

```sh
git clone https://github.com/open-telemetry/opentelemetry-ebpf-profiler.git
cd opentelemetry-ebpf-profiler
git checkout 39d09634147c707f035ddda78186054bfe037629
make ebpf otelcol-ebpf-profiler
```

### Rootless mode requires a dynamic collector

The default `make` target sets `CGO_ENABLED=0` and produces a statically linked
executable with no `PT_INTERP`, so `LD_PRELOAD` (and the bpftime seccomp
constructor) never runs. Rebuild the collector as a dynamic ELF (build flags
only, no upstream source change):

```sh
cd cmd/otelcol-ebpf-profiler
CGO_ENABLED=1 go build -tags "osusergo,netgo" \
  -ldflags "-linkmode=external" -o ../../otelcol-ebpf-profiler-dyn
```

Verify with `readelf -l otelcol-ebpf-profiler-dyn | grep INTERP` and point
`OTEL_COLLECTOR_BIN` at this `*-dyn` binary.

## Run (rootless userspace, no sudo)

From this directory, point the example at the dynamic collector. The script
auto-detects the victim's `libc.so.6` via `ldd` (override with `LIBC_PATH`):

```sh
cc -O2 -g -Wall -Wextra victim-src/victim.c -o victim
OTEL_COLLECTOR_BIN=/path/to/opentelemetry-ebpf-profiler/otelcol-ebpf-profiler-dyn \
  ./scripts/run.sh
```

Useful overrides: `BUILD_DIR` (or `BPFTIME_REPO_ROOT`), `RUN_SECONDS`,
`LOG_DIR`, `LIBC_PATH`, `BPFTIME_SHM_MEMORY_MB`. The script fails unless all of
the following are observed:

1. `libbpftime-syscall-server.so` enters rootless seccomp mode and creates both
   `malloc` and `free` userspace uprobe perf-event handlers on `libc.so.6`;
2. the collector logs `Attached probes` after emulating both `BPF_LINK_CREATE`
   perf-event links (with `bpf_cookie`) in userspace;
3. `libbpftime-agent.so` finishes attaching inside the victim (`Attach
   successfully`, or `Attach finished with ...` when the upstream profiler's
   kernel-only tracepoint/perf handlers are skipped in userspace);
4. the collector exports a `Profiles` payload whose `process.executable.name`
   is `victim`.

Logs are written under `.run-logs/<timestamp>/`: `collector.log`,
`bpftime-collector.log`, `bpftime-victim.log`, and `victim.log`.
