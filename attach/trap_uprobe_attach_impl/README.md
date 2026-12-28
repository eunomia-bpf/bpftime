# Trap based uprobe attach backend

The `#![no_std]` Rust engine implements entry, return, override and replacement
probes. `bpftime_trap::register` registers the backend with a C attach context.
The build selects traps on riscv64. The x86_64 and aarch64 decoders support
a subset of entry instructions and leave the platform defaults unchanged.

## How it works

1. `attach` decodes the first instruction of the target function, saves it,
   and installs a breakpoint. On RISC-V this uses `ebreak` or `c.ebreak`. When it is
   naturally aligned the write is a single atomic store. When a 4-byte
   instruction sits at a 2-byte boundary, a three-phase protocol via
   `c.ebreak` (0x9002) ensures every intermediate state is a valid trap.
2. The breakpoint raises `SIGTRAP`. The handler looks the faulting pc up in
   retained breakpoint records, builds a kernel style `pt_regs`
   from the `ucontext_t`, and runs the attached callbacks or eBPF programs
   on the interrupted thread. Trap, inline and Frida use the same runtime
   point registry and dispatch lease. The process fork handler resets the
   return stacks of vanished threads and preserves the caller’s frames.
3. The original instruction is then either
   - executed out of line: it was copied into an executable slot followed
     by another breakpoint. The handler redirects the pc to the slot, the
     instruction runs, the second trap brings the thread back and the pc is
     set to the instruction after the probe.
   - emulated in software when it is pc-relative or a control transfer
     (`auipc/jal/jalr/branches/c.j/c.jr/c.jalr/c.beqz/c.bnez`).
   Because the instruction is never restored in place, no event is lost when
   many threads hit the probe at once.
4. uretprobes replace the return address (`ra`) with a single breakpoint
   in the backend’s executable text. The original return address is kept on a
   per-thread shadow stack; when the trampoline traps, the return callbacks
   run and the pc is set to the real return address.
5. Filter and replacement probes write the result and caller PC into the
   saved registers. On x86-64 they also pop the return address from the
   saved stack pointer. Execution resumes without entering the function body.

## Host process contract

- The `SIGTRAP` handler chains to whatever handler the host had installed.
  Signals that do not originate from one of our breakpoints are forwarded
  unchanged. If the host installs its own handler later, the next attach
  puts ours back in front and forwards to the new one.
- Handler state comes from a statically initialized pool of 1024 slots.
  A thread's first hit claims a slot using lock-free atomics. Idle slots
  are returned once no callback or pending return probe needs them. Only
  small, trivially initialized fields use initial-exec TLS; no dynamic TLS
  resolution, TLS destructor registration, allocation or locking is needed
  on first access. Late loading requires
  the loader to have enough static TLS space for these small fields; otherwise
  `dlopen` fails before any breakpoint is installed.
- Runtime-managed BPF links call `rs_load(program, true, ...)` before
  installing a trap. Every helper number and concrete implementation must match the runtime
  list of audited helpers; unaudited helpers return `-ENOTSUP` at admission.
  Currently accepted built-ins are function IP, attach cookie, return override
  and the trap argument/return helpers. Map operations, printing, tail calls,
  dynamic stack collection, AOT objects, and custom VMs are not
  admitted. Accepted programs are eagerly JIT-compiled; an unavailable JIT
  also rejects admission. Ordinary execution and other backends retain their
  existing behavior.
- Native callbacks and manually supplied opaque eBPF callbacks must themselves
  obey the async-signal-safe contract: no allocation, locks, logging, throwing,
  or attach/detach operations. The backend cannot inspect arbitrary native code.
  Runtime BPF execution rejects an unprepared program even if called manually
  from such a callback. `generate_stack` returns null on this backend.
- Patching a 4-byte instruction at a 2-byte boundary uses a three-phase
  protocol: (1) write `c.ebreak` into the low half, (2) write the
  intended high half, (3) write the intended low half, with icache flushes
  between phases. Every intermediate state is a trapping compressed
  instruction, so no hart can fetch a torn non-trapping word.
- Re-entrancy: if a callback invokes a probed function, the nested hit runs
  the original instruction without callbacks instead of recursing. The
  outermost handler releases an idle slot while its own depth is still counted,
  then restores the previous depth. Pending return frames keep the slot on the
  interrupted thread and are never cleared transiently.

## Limitations

- Two signal deliveries per hit. Measured on a 32-core riscv64 host
  (Release build): ~5.7 µs per uprobe hit and ~8.7 µs per
  uprobe+uretprobe pair on one thread; with 8 threads hitting the same
  probe the aggregate throughput barely grows because the kernel
  serializes signal delivery within a process.
- The first instruction must be decodable and relocatable. Functions that
  already start with a breakpoint are rejected with `-ENOTSUP`.
- A uretprobe replaces the return address, so unwinding through the probed
  function (C++ exceptions, `backtrace()` from inside it) sees the
  trampoline instead of the caller. This is the same limitation the frida
  backend and kernel uretprobes have.
- Breakpoint records, out-of-line slots and published dispatch heads survive
  detach so delayed traps can resume. Removal returns `-EBUSY` while a
  callback holds a lease. Successful removal frees the callback record.
- Slot or return-stack exhaustion skips only the affected probe operation and
  resumes the original instruction. A thread exiting with pending return
  probes can retain a pool slot; no per-thread VMA is created in the handler.
- Code patching preserves each page's original permissions and never removes
  EXEC as a fallback for a rejected writable mapping. Restoration failures
  return `-EIO`, even if a retry succeeds. Failed arming rolls back through a
  new permission acquisition; if rollback is denied, the retained trap site
  has no callbacks and still resumes the original instruction. Persistent OS
  refusal can leave permissions degraded and is never reported as success.

## Historical performance comparison before the Rust port

Per-call latency (ns) across three uprobe backends.  Lower is better.

### Environment

| | x86\_64 (frida / kernel) | riscv64 (trap) |
|---|---|---|
| **CPU** | Xeon Platinum 8259CL 2.50 GHz, 24 cores | SG2042 (C920), 32 cores |
| **Kernel** | 6.8.0 | 6.6 |
| **Build** | Release, ubpf JIT | Release |

### Results (ns/call, avg of 5 runs)

| Probe type | Baseline | Kernel | Frida (userspace) | Trap (userspace) |
|---|---:|---:|---:|---:|
| **uprobe** | 4.9 | 4706 | 1346 | 5654 |
| **uretprobe** | 4.4 | 5444 | 1339 | 8479 |
| **uprobe + uretprobe** | 5.0 | 5782 | 2579 | 8655 |

- All numbers measured 2026-09-05, 5 runs, single thread.
  Frida/kernel: 100k iterations on x86\_64.  Trap: 200k iterations on
  riscv64.
- **Kernel uprobe** crosses into the kernel for every hit; the frida and
  trap backends stay entirely in userspace.
- Frida is ~3.5x faster than kernel uprobe on this workload.
- The trap backend's uretprobe cost (~8.5 µs) dominates uprobe+uretprobe
  because uretprobe itself requires two signal deliveries (entry
  breakpoint + return trampoline breakpoint), same as a standalone
  uprobe+uretprobe pair.

## Layout

| File | Purpose |
|---|---|
| `src/lib.rs`, `src/patch.rs` | Probe registration, code patches and page permissions |
| `../common/src/target.rs` | Target parsing (`addr` or `module:offset`) |
| `../common/src/uprobe.rs` | Symbol and module resolution |
| `src/signal.rs`, `src/state.rs` | SIGTRAP handler, helpers and `#![forbid(unsafe_code)]` dispatch & return-stack pool |
| `src/arch.rs` | Shared register access and architecture selection |
| `src/{riscv64,aarch64,x86_64}.rs` | Instruction decoding and register access |
| `tests/unit/` | Native API, probe dispatch and patch failure tests |
| `tests/late_test.rs`, `tests/common/audit.rs` | Late injection and signal safety checks |

The tests run natively and under `qemu-user` for riscv64; see
[the cross-build workflow](../../.github/workflows/test-riscv64.yml).
The native API cases run with the unit tests. The late-injection test loads
the Rust fixture after creating four worker threads and counts allocation,
mutex and dynamic TLS calls inside the handler. Run both from the repository
root in Bash on Linux.

```bash
cargo test --locked --offline -p bpftime_trap
cargo rustc --release --locked --offline -p bpftime_trap --features bpftime_runtime/std \
  --target-dir target/trap-fixture --crate-type cdylib -- --cfg trap_fixture \
  -Clink-arg=-Wl,--wrap={malloc,calloc,realloc,free,pthread_mutex_lock,__tls_get_addr}
BPFTIME_TRAP_MODULE="$PWD/target/trap-fixture/release/libbpftime_trap.so" \
  cargo test --locked --offline -p bpftime_trap --features bpftime_runtime/std --test late_test
```

With runtime unit testing and libbpf enabled, run `bpftime_runtime_tests` on
native RISC-V to cover the complete runtime link admission path. The QEMU
workflow runs the trap eBPF integration and direct program admission tests;
the shared-memory link admission test also requires robust futex support
(`set_robust_list`), which qemu-user does not implement. Do not disable
Boost's robust mutexes to make that test pass under emulation.

For native concurrency and signal-safety evidence, run the repository harness
on a riscv64 host:

```console
./.github/script/test-riscv64-native-trap.sh
```

The harness requires a clean tracked worktree, then records the exact commit,
kernel, and CPU topology before running the 2-mod-4 three-phase patch stress
case, allocator/TLS safety cases, and late injection test. It rejects
non-riscv64 and qemu-user execution. Because a full-system riscv64 virtual
machine also reports `riscv64`, attach separate operator provenance when the
result is intended to demonstrate physical-hardware execution.
