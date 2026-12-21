# Manual

🚧 It's at an early stage and may contain bugs on more platforms and eBPF programs. We are working on to improve the stability and compatibility. It's not suitable for production use now.

If you find any bugs or suggestions, please feel free to open an issue, thanks!

## Table of Contents

- [Manual](#manual)
  - [Table of Contents](#table-of-contents)
  - [Uprobe and uretprobe](#uprobe-and-uretprobe)
  - [Syscall tracing](#syscall-tracing)
  - [Run with LD\_PRELOAD directly](#run-with-ld_preload-directly)
  - [Configurations for runtime](#configurations-for-runtime)
    - [Run with JIT enabled or disabled](#run-with-jit-enabled-or-disabled)
    - [Run with kernel eBPF and kernel verifier](#run-with-kernel-ebpf-and-kernel-verifier)
    - [Control Log Level](#control-log-level)
    - [Controlling the Log Path](#controlling-the-log-path)
    - [Allow external maps](#allow-external-maps)
    - [Set memory size for shared memory maps](#set-memory-size-for-shared-memory-maps)
    - [Use fuzzy stack unwinding](#use-fuzzy-stack-unwinding)
    - [Environment variable reference](#environment-variable-reference)
  - [Verifier](#verifier)

## Uprobe and uretprobe

With `bpftime`, you can build eBPF applications using familiar tools like clang and libbpf, and execute them in userspace. For instance, the `malloc` eBPF program traces malloc calls using uprobe and aggregates the counts using a hash map.

You can refer to [installation.md](installation.md) for how to build the project.

To get started, you can build and run a libbpf based eBPF program starts with `bpftime` cli:

```console
make -C example/malloc # Build the eBPF program example
bpftime load ./example/malloc/malloc
```

In another shell, Run the target program with eBPF inside:

```console
$ bpftime start ./example/malloc/victim
malloc called from pid 250215
continue malloc...
malloc called from pid 250215
```

You can also dynamically attach the eBPF program with a running process:

```console
$ ./example/malloc/victim & echo $! # The pid is 101771
[1] 101771
101771
continue malloc...
continue malloc...
```

And attach to it:

```console
$ sudo bpftime attach 101771 # You may need to run make install in root
Inject: "/root/.bpftime/libbpftime-agent.so"
Successfully injected. ID: 1
```

You can see the output from original program:

```console
$ bpftime load ./example/malloc/malloc
...
12:44:35 
        pid=247299      malloc calls: 10
        pid=247322      malloc calls: 10
```

Alternatively, you can also run our sample eBPF program directly in the kernel eBPF, to see the similar output:

```console
$ sudo example/malloc/malloc
15:38:05
        pid=30415       malloc calls: 1079
        pid=30393       malloc calls: 203
        pid=29882       malloc calls: 1076
        pid=34809       malloc calls: 8
```

## Syscall tracing

An example can be found at [example/tracing/bcc-libbpf-tools](https://github.com/eunomia-bpf/bpftime/tree/master/example/tracing/bcc-libbpf-tools)

```console
$ make -C example/tracing/bcc-libbpf-tools
$ sudo ~/.bpftime/bpftime load ./example/tracing/bcc-libbpf-tools/opensnoop
[2023-10-09 04:36:33.891] [info] manager constructed
[2023-10-09 04:36:33.892] [info] global_shm_open_type 0 for bpftime_maps_shm
[2023-10-09 04:36:33][info][23999] Enabling helper groups ffi, kernel, shm_map by default
PID    COMM              FD ERR PATH
72101  victim             3   0 test.txt
72101  victim             3   0 test.txt
72101  victim             3   0 test.txt
72101  victim             3   0 test.txt
```

In another terminal, run the victim program:

```console
$ sudo ~/.bpftime/bpftime start -s cat /etc/hostname
[2023-10-09 04:38:16.196] [info] Entering new main..
[2023-10-09 04:38:16.197] [info] Using agent /root/.bpftime/libbpftime-agent.so
[2023-10-09 04:38:16.198] [info] Page zero setted up..
[2023-10-09 04:38:16.198] [info] Rewriting executable segments..
[2023-10-09 04:38:19.260] [info] Loading dynamic library..
...
test.txt closed
Opening test.txt
test.txt opened, fd=3
Closing test.txt...
```

## Run with LD_PRELOAD directly

If the command line interface is not enough, you can also run the eBPF program with `LD_PRELOAD` directly.

The command line tool is a wrapper of `LD_PRELOAD` and can work with `ptrace` to inject the runtime shared library into a running target process.

Run the eBPF tool with libbpf:

```sh
LD_PRELOAD=build/syscall-server/libbpftime-syscall-server.so example/malloc/malloc
```

Start the target program to trace:

```sh
LD_PRELOAD=build/agent/libbpftime-agent.so example/malloc/victim
```

## Configurations for runtime

Some configurations can be set in the environment variables to control the runtime behavior. See the [runtime configuration parser](runtime/src/config.rs) for defaults and validation.

### Run with JIT enabled or disabled

If the performance is not good enough, you can try to enable JIT. The JIT is enabled by default in new version.

Set `BPFTIME_DISABLE_JIT=true` in the server to disable JIT, for example, when running the server:

```sh
LD_PRELOAD=~/.bpftime/libbpftime-syscall-server.so BPFTIME_DISABLE_JIT=true example/malloc/malloc
```

The default behavior is using LLVM JIT, you can also use ubpf JIT by compile with LLVM JIT enabled. See [installation.md](installation.md) for more details.

### Run with kernel eBPF and kernel verifier

You can run eBPF programs in userspace together with the Linux kernel eBPF loader and kernel verifier via `libbpftime-syscall-server.so`. The kernel must have eBPF support enabled, and the kernel version must be new enough to support mmap eBPF maps.

Kernel-user maps are **off by default** in the preload library. If probes in the target process need kernel maps, rebuild with `-DBPFTIME_AGENT_ENABLE_KERNEL_USER_MAP=ON` and `-DBPFTIME_BUILD_WITH_LIBBPF=ON`. Without this support, kernel-user map lookups silently return `NULL` even for existing keys, and updates, deletes and perf output return `-EOPNOTSUPP`.

The syscall server includes kernel map support whenever libbpf is enabled. Linux syscall tracing works even without libbpf.

- Use `BPFTIME_RUN_WITH_KERNEL` to load the eBPF application with the kernel eBPF loader and kernel verifier. The program is loaded into the kernel for verification and can still run in userspace with the bpftime agent.
- Use `BPFTIME_NOT_LOAD_PATTERN` to skip loading matching eBPF programs into the kernel when `BPFTIME_RUN_WITH_KERNEL` is set (regular expression on program name), which skips userspace-only programs unsupported by the kernel verifier.

```sh
BPFTIME_NOT_LOAD_PATTERN=start_.* BPFTIME_RUN_WITH_KERNEL=true LD_PRELOAD=~/.bpftime/libbpftime-syscall-server.so example/malloc/malloc
```

Note: legacy kernel daemon mode (`daemon/`) was archived at commit `f6b464f` and removed from `master`; use `BPFTIME_RUN_WITH_KERNEL=true` with `libbpftime-syscall-server.so` for kernel/userspace cooperation.

### Control Log Level

Set `SPDLOG_LEVEL` to control the log level. If it is unset or empty, bpftime
uses `BPFTIME_LOG_LEVEL`. For example, `bpftime load --spdlog-level off`
silences the server even if your shell exports `BPFTIME_LOG_LEVEL=debug`.

To enable debug logging for the server:

```sh
SPDLOG_LEVEL=debug LD_PRELOAD=~/.bpftime/libbpftime-syscall-server.so example/malloc/malloc
```

Available log level include:

- trace
- debug
- info
- warn
- err
- critical
- off

See <https://github.com/gabime/spdlog/blob/v1.x/include/spdlog/cfg/env.h> for more details.

Log can also be controled at compile time by specifying `-DSPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_INFO` in the cmake compile command.

### Controlling the Log Path

Logging is silent by default. Set `BPFTIME_LOG_OUTPUT` to `console` or a file path. Files rotate at 5 MiB with two backups.

To send logs to `stderr`:

```sh
BPFTIME_LOG_OUTPUT=console LD_PRELOAD=~/.bpftime/libbpftime-syscall-server.so example/malloc/malloc
```

To send logs to a specific file:

```sh
BPFTIME_LOG_OUTPUT=./mylog.txt LD_PRELOAD=~/.bpftime/libbpftime-syscall-server.so example/malloc/malloc
```

### Allow external maps

Sometimes you may want to use external maps which bpftime does not support, for example, load a XDP program with a self define map in shared memory, and use own tools to run it.

- Set `BPFTIME_ALLOW_EXTERNAL_MAPS` to allow external(Unsupport) maps load with the bpftime syscall-server library, for example:

```sh
BPFTIME_ALLOW_EXTERNAL_MAPS=true LD_PRELOAD=~/.bpftime/libbpftime-syscall-server.so userspace-xdp/xdp_loader
```

### Set memory size for shared memory maps

Sometimes larger maps may need more memory, you can set the memory size for shared memory maps by setting `BPFTIME_SHM_MEMORY_MB` in the server. The size is in MB, for example, when running the server:

```sh
BPFTIME_SHM_MEMORY_MB=1024 LD_PRELOAD=~/.bpftime/libbpftime-syscall-server.so example/malloc/malloc
```

The shared memory also contains the handler table. Its capacity can be set with `BPFTIME_MAX_FD_COUNT` (the default is 6144), and larger values require more shared memory before any maps or perf buffers are allocated. If startup reports insufficient shared memory, increase `BPFTIME_SHM_MEMORY_MB` or reduce `BPFTIME_MAX_FD_COUNT`. Allocation failures while creating a perf buffer are reported to the caller as `ENOMEM`.

Handler names use fixed inline shared-memory buffers instead of heap-backed
strings: map and program names hold up to 39 bytes, uprobe module paths up to
159 bytes, and kprobe function names and custom attach arguments up to 127
bytes. A longer kprobe name or attach argument, such as a mangled C++ kernel
symbol, spills into a preallocated shared pool of 32 slots of 2047 bytes each,
so long symbols keep attaching across processes. Names past their hard limit
return `ENAMETOOLONG` rather than being truncated.

### Use fuzzy stack unwinding

User stack collection uses Frida's accurate backtracer by default. For stripped
binaries where accurate unwinding cannot recover enough frames, select the fuzzy
backtracer when starting the loader:

```sh
bpftime load --fuzzy-backtracer bpftrace simple.bt
```

The equivalent environment variable is `BPFTIME_FRIDA_FUZZY_BACKTRACER=true`.
It affects user stack collection after the agent attaches; omit it to keep the
default accurate unwinding behavior.

### Environment variable reference

Every `BPFTIME_*` variable that the runtime, the agent, the syscall server and the attach backends read on master, with the code that reads it. Variables in `runtime/src/config.rs` are read by the loader (syscall server) and stored in shared memory, so agents use the loader's values; the others are read directly by the process named in the "Read in" column.

A new environment variable needs a maintainer's agreement before it is added, in an issue or in a maintainer's comment on the pull request ([`DECISIONS.md`](DECISIONS.md), 2026-11-26 and 2026-12-14).

General runtime:

| Variable | Read in | Effect |
| --- | --- | --- |
| `BPFTIME_GLOBAL_SHM_NAME` | `config.rs` | Name of the shared-memory segment. Default `bpftime_maps_shm`. |
| `BPFTIME_SHM_MEMORY_MB` | `config.rs` | Size of the segment in MB, clamped to 1–10240. Default 50. |
| `BPFTIME_MAX_FD_COUNT` | `config.rs` | Size of the handler (fd) table, clamped to 128–1048576. Default 6144. |
| `BPFTIME_LOG_OUTPUT` | `config.rs`, `attach/text_segment_transformer/src/lib.rs` | Log destination: a file path or `console`. See [Controlling the Log Path](#controlling-the-log-path). |
| `BPFTIME_DISABLE_JIT` | `config.rs` | Set (any value) to run programs in the interpreter. |
| `BPFTIME_VM_NAME` | `config.rs` | VM backend, `llvm` or `ubpf`. Default `llvm` when built with the LLVM JIT, otherwise `ubpf`. |
| `BPFTIME_VERIFIER_LEVEL` | `config.rs` | Userspace verifier mode: `STRICT`, `WARNING` (default) or `NO_VERIFY`. See [Verifier](#verifier). |
| `BPFTIME_HELPER_GROUPS` | `config.rs` | Comma-separated helper groups to enable (`kernel`, `ufunc`, `shm_map`). Unset enables all three. |
| `BPFTIME_ALLOW_EXTERNAL_MAPS` | `config.rs` | Set to accept map types bpftime does not implement. See [Allow external maps](#allow-external-maps). |
| `BPFTIME_FRIDA_FUZZY_BACKTRACER` | `config.rs` | Set to use Frida's fuzzy stack unwinder. See [Use fuzzy stack unwinding](#use-fuzzy-stack-unwinding). |
| `BPFTIME_PROBE_READ_WINDOW_BYTES` | `config.rs` | Read-ahead window of the probe-read cache, 0–512 bytes. Default 512. |
| `BPFTIME_PROBE_READ_LOOKBEHIND_BYTES` | `config.rs` | Bytes the window starts before the requested address, 0–512 and at most the window. Default 64. |
| `BPFTIME_ASYNC_EXEC` | `config.rs` | Allowlist (`<glob_or_#index>[:nth]`) of programs to run out of process in the loader, at entry or at their N-th `bpf_tail_call` (`DECISIONS.md`, 2026-12-13). Unset: every program runs synchronously. |
| `BPFTIME_ASYNC_EXEC_QUEUE_SIZE` | `config.rs` | Ring size for those runs, rounded up to a power of two in 16–512. Default 128. |
| `BPFTIME_ASYNC_EXEC_STACK_SIZE` | `config.rs` | Stack snapshot bytes captured with each queued run, 0–65536. Default 16384. |

Agent start-up (`runtime/src/config.rs`, read before the agent touches shared memory):

| Variable | Effect |
| --- | --- |
| `BPFTIME_AGENT_ALLOW_PROCESS` | Comma-separated process names (argv[0] or executable basename). When set, the agent only activates in matching processes. |
| `BPFTIME_AGENT_DENY_PROCESS` | Comma-separated process names the agent skips. Deny wins over allow. |
| `BPFTIME_ENABLE_AGENT_IPC` | Non-empty and not `0`: start the agent's IPC socket even when the agent was not injected with `bpftime attach`. `bpftime` sets it when asked to. |
| `BPFTIME_HOST_PROCFS` | Path of the host's procfs, used to translate container pids and tids to host ids. |
| `BPFTIME_GO_SECCOMP` | Set to capture the loader's syscalls through seccomp user notification (rootless mode); also sends logs to the console when `BPFTIME_LOG_OUTPUT` is unset. |
| `BPFTIME_SYSTEM_ANALYSIS_TPBASE_OFFSET` | Thread-pointer offset used to emulate the kernel's `task_struct` lookups for the system-analysis helpers (x86_64). |

Syscall server (loader):

| Variable | Read in | Effect |
| --- | --- | --- |
| `BPFTIME_RUN_WITH_KERNEL` | `syscall_context.cpp` | Set to load programs and maps into the kernel as well. See [Run with kernel eBPF and kernel verifier](#run-with-kernel-ebpf-and-kernel-verifier). |
| `BPFTIME_NOT_LOAD_PATTERN` | `syscall_context.cpp` | With `BPFTIME_RUN_WITH_KERNEL`, programs whose name fully matches this regular expression are replaced by a trivial program in the kernel, so the kernel verifier does not reject them; they still run in userspace. |
| `BPFTIME_KALLSYMS_PATH` | `syscall_server_utils.cpp` | Serve this file in place of `/proc/kallsyms`. |
| `BPFTIME_BTF_PATH` | `syscall_server_utils.cpp` | Serve this file in place of `/sys/kernel/btf/vmlinux`. |
| `BPFTIME_PERF_STACK_BYTES` | `attach/perf_event_attach_impl/include/perf_event_sampler.hpp` | User stack bytes per software perf-event sample, 1024–65528. Default 8192. |
| `BPFTIME_PERF_RING_PAGES` | `attach/perf_event_attach_impl/include/perf_event_sampler.hpp` | Data pages per thread of the software perf-event ring, up to 1024. Default 16. |
| `BPFTIME_SYSTEM_ANALYSIS_TPBASE_ADDRESS` | `syscall_context.cpp` | With `BPFTIME_SYSTEM_ANALYSIS_TPBASE_OFFSET`, the address that system-analysis requests read as the thread base (x86_64). |
| `BPFTIME_SYSTEM_ANALYSIS_PTREGS_OFFSET` | `syscall_context.cpp` | `pt_regs` offset for userspace `sys_enter` emulation; `0` disables the emulation. |

Text-segment transformer (`attach/text_segment_transformer/src/lib.rs`):

| Variable | Effect |
| --- | --- |
| `BPFTIME_SKIP_TEXT_SEGMENT_TRACER` | Set to skip the syscall rewrite of the text segment (rootless deployments that capture syscalls through seccomp). |
| `BPFTIME_AGENT_USE_DLOPEN` | Set to load the agent with `dlopen` in the current namespace instead of `dlmopen` when injected with Frida. |

GPU:

| Variable | Read in | Effect |
| --- | --- | --- |
| `BPFTIME_CUDA_DEVICE` | `nv_attach_impl` | CUDA device index. Default 0. |
| `BPFTIME_CUDA_ROOT` | `nv_attach_impl`, `bpftime` CLI | CUDA toolkit root, checked before `CUDA_HOME` and `CUDA_PATH`. |
| `BPFTIME_CUOBJDUMP` | `nv_attach_impl`, `bpftime` CLI | `cuobjdump` to use: an absolute path or a name looked up in `PATH`. |
| `BPFTIME_CUDA_LATE_PTX_DIR` | `nv_attach_impl` | Directory of PTX extracted beforehand, used instead of running `cuobjdump` in the target. |
| `BPFTIME_CUDA_DISABLE_CUOBJDUMP` | `nv_attach_impl` | `1`: never run `cuobjdump` for PTX extraction. |
| `BPFTIME_PTXPASS_LIBRARIES` | `nv_attach_impl` | PTX pass libraries to load instead of the built-in default. |
| `BPFTIME_PTX_COMPILER_LIB` | `nv_attach_impl` | Path of the PTX compiler library. |
| `BPFTIME_SM_ARCH` | `nv_attach_utils.cpp` | GPU SM architecture (for example `sm_80`) instead of the detected one. |
| `BPFTIME_GPU_ARRAY_GDRCOPY` | `config.rs` | `1`: use GDRCopy for host-side lookups in GPU array maps. |
| `BPFTIME_GPU_ARRAY_GDRCOPY_MAX_PER_KEY_BYTES` | `config.rs` | Largest per-key value the GDRCopy path handles, up to 1 GiB; `0` means no limit. |
| `BPFTIME_MAP_GPU_THREAD_COUNT` | `config.rs` | Thread count GPU maps are sized for, instead of the count in the map attributes. |
| `BPFTIME_ROCM_ATTACH` | `agent.cpp` | `1`: let the agent register as a ROCm profiler tool. `bpftime start --rocm` sets it. |

`BPFTIME_USED` is set by the agent in the processes it runs in; `BPFTIME_LUTHIER_*` and `BPFTIME_TEST_AGENT_READY` are only read by the ROCm example tools.

## Verifier

Since the primary goal of bpftime is to stay aligned with kernel eBPF, it is recommended to use the kernel's eBPF verifier to ensure program safety.

You can set the `BPFTIME_RUN_WITH_KERNEL` environment variable to allow the program to load into the kernel and be verified by the kernel verifier:

```sh
BPFTIME_RUN_WITH_KERNEL=true LD_PRELOAD=~/.bpftime/libbpftime-syscall-server.so example/malloc/malloc
```

If the kernel verifier is not available, you can enable the `ENABLE_EBPF_VERIFIER` option during the bpftime build process to use the `PREVAIL` userspace eBPF verifier:

```sh
cmake -DENABLE_EBPF_VERIFIER=YES -DCMAKE_BUILD_TYPE=Release -S . -B build
```
