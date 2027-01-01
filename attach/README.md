# bpftime attach backends

Backends register `Ops` with the process-wide attachment context.
The runtime groups links by backend, parsed target and event type.
Inline and Frida share dispatch across compatible types at one address.
Frida detaches each listener when its last member leaves. Gum cannot combine
`gum_interceptor_replace` with `gum_interceptor_attach` at one address, so
mixing override or replacement with entry or return probes returns `-EEXIST`.
The runtime guards callback entry and suppression. `common/` provides helper
registration and target resolution. Native callers use
`common/include/attach_callback.h` and `common/include/bpftime_pt_regs.h`.

## Choosing a backend

| Backend | Purpose |
| --- | --- |
| `frida_uprobe_attach_impl` | Function entry (6), return (7), override (1008) and replacement (1009) on Linux and macOS |
| `trap_uprobe_attach_impl` | Linux breakpoint probes using SIGTRAP |
| `inline_hook_attach_impl` | Linux inline probes with the same four attach types |
| `syscall_trace_attach_impl` | Entry and exit dispatch for individual syscalls or all syscalls |
| `perf_event_attach_impl` | Software sampling and raw system calls for the syscall server |
| `kernel_user_map_impl` | Kernel map access for builds with libbpf |
| `nv_attach_impl` and `rocm_attach_impl` | Device instrumentation with the matching GPU and SDK |

On Linux, Frida, Trap and inline hooks share the `/proc/self/maps` resolver in `common/`.
The `inline-hook` feature also enables ELF symbol lookup for named targets.

## Syscall interception

The text segment transformer runs before the agent as a separate shared
object. It redirects syscall instructions to the dispatcher, which invokes
registered programs and calls the original syscall unless overridden.

The rootless seccomp user-notification path lives in `syscall-server/`.
It intercepts raw syscalls as well as libc calls. The server uses the perf
backend directly and drains samples in its epoll loop. Neither path in the
CPU-only server requires Frida or Capstone.

Do not add a new shared object under `attach/` without explicit user approval.

## Linux inline probes

Linux x86-64 and AArch64 default to verihook, Linux RISC-V to traps and
macOS to Frida Gum. Initialize `third_party/bpftime-inline-hook` for default
Linux builds.

```sh
git submodule update --init third_party/bpftime-inline-hook
make inline-hook PROFILE=release
```

`target/inline-hook/release` links to the regular `target/release` libraries.
Omit `PROFILE=release` for debug. The CLI still uses Frida Core for injection.
For Frida Gum on Linux, run `make deps` and pass `--no-default-features --features bpftime_frida`
(add `,uprobes` for Frida preload tests; `--features uprobes` tests the default backend).

Preload and late loading require sufficient static TLS. Each thread tracks
up to 22 pending returns, pinning each site through its callback. Deeper
calls skip return callbacks. On x86-64, saving extended registers takes
2688 bytes of aligned stack.

One context holds up to 1024 distinct target sites (`verihook` registry
capacity). A 1025th site fails with `-ENOSPC` (`-28`); the agent keeps the
other probes armed and logs `handler(s) could not be instantiated` and
`Attach finished with … handler(s) not instantiated`. The syscall server
prints warnings and errors (including these dropped-handler messages) to
`stderr` by default; info, debug and raw trace text stay silent. Set
`BPFTIME_LOG_OUTPUT` (for example `console`) for the full log stream; see
`runtime/README.md`.

The `no_std` backend registers all four probe types through
`bpftime_inline_hook::register`. Targets accept a decimal address,
`module:decimal_file_offset` or `module:symbol`. An empty module denotes
the main executable. Both `self` and the current numeric PID work in
`/proc/<pid>/map_files/<range>`. Keep modules mapped through reclamation.
One patch serves each address. Links run in registration order within each phase.
An explicit override, including zero, skips the original and return probe.
A successful replacement supplies its program result. Each callback sees
a fresh register snapshot. The backend does not save or restore `errno`, so
changes made by a callback are visible to the caller.

Offset probes keep the full register frame. Default `IH_LIVE` patches atomic
prologues anywhere and relocatable prologues in single-threaded processes;
multi-threaded non-atomic prologues return `-EOPNOTSUPP` without RT-signal
thread parking or traps.

`BPFTIME_INLINE_HOOK_QUIESCENT=1` permits retrying an unsupported live
patch (`-EOPNOTSUPP`, no handle) with `IH_QUIESCENT`, which removes
execute permission temporarily. Exclude all execution on affected pages
during every patch, including late attachments.

A child retains only the caller’s leases. Fork preparation timeout disables dispatch until exec.
Retry `-EBUSY` after active callbacks exit. The last detach disables the
patch for reuse. Call `bpftime_inline_hook::reclaim_quiescent()` only after
excluding all target-page execution, parked calls, signal handlers and
pending returns. Otherwise leave disabled patches resident.

Entry-only calls reserve no return frame; leave probes automatically use
`IH_STACK_FRAME` (standard 16-byte ABI frame for SP/FP/PC DWARF unwinders) on
statically proven register-only targets and zero-byte entry SP shift otherwise.
Nonlocal unwinding through a pending return probe is unsupported; shadow stacks block x86 returns.
See the [integration limits](../third_party/bpftime-inline-hook/docs/bpftime-integration.md).
