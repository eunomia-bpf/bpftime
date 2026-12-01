# Software-clock sampling

On Linux x86-64, the CLI can drive userspace `PERF_EVENT` programs from native
software-clock records while acting as the workload parent:

```sh
BPFTIME_GO_SECCOMP=1 LD_PRELOAD=/path/libbpftime-syscall-server.so collector
# After the collector has created its clock links, in a second terminal:
bpftime start --sample application arguments
```

Both commands use the same `BPFTIME_GLOBAL_SHM_NAME`. The CLI preloads the
agent in the application and preserves its exit status. An unavailable sampler
prints a CLI diagnostic and releases the application to continue. Sampling
uses the caller's ordinary native-perf and process-memory permissions. On
systems allowing per-task software perf, this works for an unprivileged parent
and its descendants. The collector, CLI and agent use matching runtime builds
and a fresh shared-memory session.

Per-task sampling requires native `perf_event_open` permission, including the
container's seccomp policy and the host's perf access controls. [Docker's default
seccomp profile](https://docs.docker.com/engine/security/seccomp/) blocks this
syscall. A permission failure reports the native error and this requirement;
the CLI releases the workload and preserves its exit status.

The CLI snapshots initial `CPU_CLOCK` / `TASK_CLOCK` links and program-free
`DUMMY` mapping readers. Mapping readers retain `mmap` / `mmap2` options and
receive complete native `MMAP` / `MMAP2` records through their existing shared
perf rings, including their requested TID/time/CPU trailer fields. This feeds
the collector's mapping-discovery path; agent-side late uprobe activation
remains a separate capability. Clock sampling and mapping events share the
same workload-parent scope and enable/close lifetime handling. Each CPU-wide event
is scoped to the launched workload and inherited by its future threads and
children. Its requested CPU and frequency/period configure the native event.
The shared event's enable state gates BPF dispatch; an enable timestamp filters
records queued before a re-enable. A weak reference ties the native ring to
the loader's event lifetime. Native fds and mappings belong to the CLI.

Native user registers, stack bytes and callchains supply the BPF context.
Target helpers supply sampled identity, comm, time, NUMA node and user reads.
Reads within the captured stack use that snapshot; other user reads use
`process_vm_readv` with a bounded read-ahead window. `libthread_db` resolves
thread pointers through the target's pthread list with bounded read attempts,
using matching local/target libc device and inode. Exec records replace the
memory descriptor and TLS cache; fork/exit records track thread lifetimes.
This initial TLS path covers glibc targets sharing the CLI's libc build.

The external backend admits its supported map, output, identity, clock,
task, read and stack helpers before execution. User build-ID stack requests
return `EOPNOTSUPP`. Kernel-memory helpers retain the runtime's synthetic task
contract. The backend's heap reads happen after the native sample: interpreter
heap traversal has asynchronous consistency. Dynamic clock-link additions,
process-free BPF tracepoint delivery and late uprobe activation remain separate
capabilities. The agent's existing event sources continue to own uprobes.

The controller performs its waiting and native resource operations in the CLI.
The sampled application uses its existing agent entrypoints. The integration
test loads actual BPF instructions through the syscall-server preload and
checks BPF-to-BPF local calls, frequency/period, a new thread's CPU migration, captured reads,
disable/resume, event closure and the application's exit status:

```sh
cmake --build build --target bpftime-cli-cpp bpftime-software-perf-test-helper \
  bpftime-syscall-server bpftime-agent
ctest --test-dir build -R '^software_perf_sampler(_llvm)?$' --output-on-failure
```

The uBPF path requires the local-call relocation correction in #1039 for
programs using BPF-to-BPF calls. The regression's relative call offset also
matches a helper ID, exercising that distinction. Builds enabling both VM
backends run this fixture with each backend explicitly selected. The LLVM
CLI factory retention correction in #1075 enables that configuration.

In builds with trace logging compiled in (such as Debug), `SPDLOG_LEVEL=trace`
also reports each decoded native sample's PID, TID,
`CLOCK_MONOTONIC` timestamp, native CPU and instruction pointer in the external
parent. The timestamp is the value passed to `bpf_ktime_get_ns`; diagnostics precede BPF dispatch and
include records subsequently skipped by admission checks. Existing logging
configuration selects the sink. This provides native identity/time evidence
for discovery diagnostics while the application retains its existing logging.
