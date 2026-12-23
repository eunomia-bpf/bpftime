# bpftime attach backends

Rust backends depend on the runtime and register a shared `Ops` value
with their context. The context copies the operations. The backend owns
the callback data until the last detach. The C++ adapter in
`base_attach_impl/` uses the layout in `runtime/include/bpftime_attach_ops.h`
for native clients and device backends.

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
| `simple_attach_impl` | Header-only helper for a single string-configured callback |

Frida and Trap share the Linux loader resolver in `common/src/uprobe.rs` (feature `uprobe`).
The standalone inline backend selects the maps-based resolver with the `inline-hook` feature.

## Syscall interception

The text segment transformer runs before the agent as a separate shared
object. It redirects syscall instructions to the dispatcher, which invokes
registered programs and calls the original syscall unless overridden.

The rootless seccomp user-notification path lives in `syscall-server/`.
It intercepts raw syscalls as well as libc calls. The server uses the perf
backend directly and drains samples in its epoll loop. Neither path in the
CPU-only server requires Frida or Capstone.

Do not add a new shared object under `attach/` without explicit user approval.

## Optional Linux inline probes

The default build needs neither the inline hook submodule nor the LLVM
compiler. To build inline probes without Frida on Linux x86-64 or AArch64,
run these commands from the repository root.

```sh
git submodule update --init third_party/bpftime-inline-hook
make inline-hook PROFILE=release
```

The preload library is written to `target/inline-hook/release/libbpftime-agent.so`.
Omit `PROFILE=release` for the debug build in `target/inline-hook/debug`.
The inline backend links the pinned `no_std` crate directly.
Inline probes use the same uBPF host VM as the default build.
For optional server-side compilation, see the [AOT build](../vm/README.md#build).

Use preload at process startup. This build supports `load`, `start` and
resident refresh. Remote injection, the static executable loader and the
syscall transformer require the default build. The inline library can also load
after startup with the default static TLS reservation. Each thread can track up
to 22 pending returns. Deeper calls run without a new return callback.
Each pending return pins its site until the callback finishes. On x86-64
the extended register save area uses 2688 bytes of aligned call stack.

The `no_std` backend registers all four probe types through
`bpftime_inline_hook::register`. Targets accept a decimal address,
`module:decimal_file_offset` or `module:symbol`. An empty module denotes
the main executable. Both `self` and the current numeric PID work in
`/proc/<pid>/map_files/<range>`. Keep modules mapped through reclamation.
The backend shares one patch per address
(1024 retained sites and 1024 links per process). Links run in registration order.
An explicit override, including zero, skips the original and return probe.
A successful replacement supplies its program result. Each callback sees
a fresh register snapshot. The backend does not save or restore `errno`, so
changes made by a callback are visible to the caller.

Attachments keep the full register frame because an offset can point inside
a function. First attachment tries `IH_LIVE`. After landing pads, x86-64 can
atomically patch a 5- to 8-byte instruction within one aligned eight-byte word.
On single-threaded Linux x86-64, verihook can also mask signals while patching
relocatable short instructions. This requires that no other task sharing the
address space executes there and no suspended signal or fiber context resumes
inside the patch window. AArch64 needs a NOP or direct branch. Only set
`BPFTIME_INLINE_HOOK_QUIESCENT=1` when **all** executions of each affected
page are excluded during patching, including later attachments. This permits
retrying an unsupported live window with `IH_QUIESCENT`. For example, run
the existing malloc loader, then start its single-threaded client with
`BPFTIME_INLINE_HOOK_QUIESCENT=1 LD_PRELOAD=$PWD/target/inline-hook/release/libbpftime-agent.so example/malloc/victim`.
Never infer quiescence from a failed live patch.

Adding a link to an active site publishes it without waiting for readers.
After a successful fork preparation, the child retains only the calling
thread's active reader. If preparation times out, the child skips callbacks.
Active callbacks make detach return `-EBUSY` for retry. The last successful
detach disables the site and reattachment reuses it. Only call
`bpftime_inline_hook::reclaim_quiescent()` after detaching all links and
excluding all target-page execution, parked calls, signal handlers and
pending returns. Otherwise leave the sites resident. Final context destruction
drains its callbacks without unmapping code. A callback can destroy its
own context. Retired links become reusable once readers drain, without
requiring page reclamation.

Entry-only calls reserve no return frame. Adding a leave probe enables
return tracking without repatching. Nonlocal unwinding through a pending
return probe is unsupported. On x86, active shadow stacks prevent installing
return probes.
Set `BPFTIME_INLINE_HOOK_STACK_FRAME=1` to pass `IH_STACK_FRAME` when attaching
sites, so active return probes save the caller return address in a 16-byte stack
frame with plain CFA/FP/RA `.eh_frame` (compatible with eBPF DWARF stack-delta
unwinders without using `r15`/`x28` as a TLS carrier). Keep it unset for targets
that read stack-passed arguments or require an unchanged stack pointer at entry.
See the [integration limits](../third_party/bpftime-inline-hook/docs/bpftime-integration.md).
