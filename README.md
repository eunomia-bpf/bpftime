# bpftime-inline-hook

A small Rust inline function-hook backend for Linux x86_64 and aarch64, implementing
the scoped architecture in [bpftime#1419](https://github.com/eunomia-bpf/bpftime/issues/1419).
It supports entry callbacks, return callbacks and integer/pointer overrides.
Both shipped crates are `#![no_std]`, with zero runtime Cargo dependencies.
The C ABI builds as a static archive and shared library; the host supplies its
usual C ABI memory routines and glibc-compatible errno TLS.

`core/` contains a conservative x86 length decoder, x86 and aarch64 PC-relative
relocators and validators. `ffi/` adds raw Linux syscalls, near allocation from
`/proc/self/maps`, W^X code generation, assembly dispatch and a fixed 64-frame
initial-exec TLS return stack. Hook hits do not allocate, lock, read procfs,
issue syscalls, register TLS destructors or change host errno/stdio. Callbacks
must follow the same constraints. Registers, flags and FP state are restored;
x86 preserves the red zone and enabled AVX/AVX-512 vector state, arm64 preserves
all Q registers and FPCR/FPSR. AMX and scalable vector callback ABIs are excluded.

Build with a current stable Rust toolchain and a C compiler:

```sh
cargo build --release -p inline-hook
# target/release/libinline_hook.a and libinline_hook.so
```

Include [include/inline_hook.h](include/inline_hook.h). For example:

```c
static void on_entry(ih_context *ctx, void *user) {
    /* Read ctx->args, ctx->gpr, ctx->ip without allocating or doing stdio. */
}
ih_options options = { .entry = on_entry, .flags = IH_QUIESCENT };
ih_site *site = 0;
int error = ih_attach(function_address, &options, &site);
/* Handle errors, retaining any non-null recovery handle. */
```

`IH_QUIESCENT` asserts that the caller has excluded execution of the target
page(s) during the first patch. `IH_LIVE` instead supports concurrent first
attachment: x86 requires an aligned eight-byte first instruction at the patch
address; aarch64 requires a NOP or direct B instruction. Unsupported windows
return `-95` unchanged. Live mode temporarily uses RWX target pages to keep
callers executable, and fails if policy denies that permission. Generated code
always transitions RW to RX. There is no general multi-instruction live patcher.

`ih_detach` atomically disables callbacks and
restores original behavior while retaining code. `ih_enable` enables the same
callback bundle again and is safe during concurrent calls. After excluding all
possible executions and pending returns, `ih_reclaim_quiescent` restores original
bytes and unmaps code. A zero in-flight count alone is insufficient. Cold
attach/reclaim calls must be serialized; no stop-the-world mechanism is used.

The ABI returns explicit negative errors: `-22` invalid, `-95` unsupported,
`-34` displacement overflow, `-28` capacity, `-74` validation, `-17` duplicate,
`-16` busy, or a raw Linux error. Full callback semantics, lifetime requirements,
failure recovery, register mapping and integration with `base_attach_impl` are
in [docs/bpftime-integration.md](docs/bpftime-integration.md).

Run tests:

```sh
cargo test -p inline-hook-core -- --nocapture
./tests/run.sh
rustup target add aarch64-unknown-linux-gnu
sudo apt-get install gcc-aarch64-linux-gnu qemu-user
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
  CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER='qemu-aarch64 -L /usr/aarch64-linux-gnu' \
  cargo test -p inline-hook-core --target aarch64-unknown-linux-gnu
./tests/run.sh aarch64
```

The differential test compares all decodable text instructions from installed
libc, libstdc++, libm, libpthread, libssl, libcrypto, libgcc_s, libpython and libz
against test-only iced-x86. It also enumerates every exported FUNC/IFUNC and
checks up to 16 bytes of its prologue, including aliases.
It includes function prologues and removes duplicate library symlinks. A separate
deterministic corpus exercises legacy/REX/VEX/EVEX prefix combinations. Unknown
instructions are counted as explicit rejections, not successful comparisons.
The C suite covers argument and return observation, override, errno, FP/vector
forwarding, red-zone/flags preservation, eight-thread detach/enable churn, signal
reentry, multithreaded fork, return-stack overflow, a parked return across detach,
real libc hooks, relocation and final byte restoration. ARM additionally tests
BTI/PACIASP return probes and overrides under qemu-user.

Current status: functional prototype on both architectures. The decoder deliberately
rejects unsupported forms, short unrelocatable entries and displacement overflow.
Return probes do not support nonlocal unwinding or CET shadow stacks. Automatic
final reclamation without external quiescence, ISA equivalence
proofs, general live multi-instruction patching, a full unwind bridge and upstream
bpftime workload integration remain. Detach retains code; the bounded retention
model demonstrates why the active counter cannot authorize final unmapping.
No bpftime source is modified here.

The optional `ih_pointer_replace` API atomically substitutes an embedding-resolved
GOT/data pointer with a supplied ABI-compatible replacement, including read-only
RELRO slots. It adds no inline hit-path work. The embedding application resolves
slots and owns function lifetimes; it can reverse the swap through the same API.

Native A/B results against Frida Gum **17.27.6**, pinned to CPU 0, median of five
million-call samples per mode:

| Hit mode | This backend | Frida Gum |
| --- | ---: | ---: |
| Entry | 110.43 ns | 108.83 ns |
| Return | 214.13 ns | 178.86 ns |
| Integer override | 106.75 ns | 260.09 ns |

The stripped shared library is **17,592 bytes on x86_64** and **67,312 bytes on
aarch64**. Native differential tests match **3,606,104** installed-library
instructions and **168,263** generated encodings. Eight concurrent first-attach
rounds pass with 16 callers on native x86 and under aarch64 qemu. Property tests
cover 97,536 validator corruptions and one million return-stack operations.

Run `taskset -c 0 ./benchmarks/run.sh` for the comparison (choose an available
CPU). Its downloaded devkit stays in `benchmarks/vendor`, outside all Cargo
build dependencies. Attach/detach, 64-hook RSS, sizes, exported corpus counts,
commands and limitations are in [docs/results.md](docs/results.md). **Automatic
final reclamation requested in round 2 is still open.**
