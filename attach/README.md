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
One patch serves each address. Links run in registration order within each phase.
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

A child retains only the caller’s leases. Fork preparation timeout disables dispatch until exec.
Retry `-EBUSY` after active callbacks exit. The last detach disables the
patch for reuse. Call `bpftime_inline_hook::reclaim_quiescent()` only after
excluding all target-page execution, parked calls, signal handlers and
pending returns. Otherwise leave disabled patches resident.

Entry-only calls reserve no return frame. Adding a leave probe enables
return tracking without repatching. The target sees its original stack pointer
and stack arguments. The return trampoline uses a zero-size frame. DWARF
walkers recover the caller through the saved `r15` (x86-64) or `x28` (AArch64).
Walkers that track only SP, FP and PC cannot evaluate that rule. The inline
stack helpers resolve pending returns from thread-local storage.

Nonlocal unwinding through a pending return probe is unsupported. On x86,
active shadow stacks prevent installing return probes.
See the [integration limits](../third_party/bpftime-inline-hook/docs/bpftime-integration.md).
