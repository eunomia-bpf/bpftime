# Static workload TLS diagnostic

These manual fixtures isolate initial-exec TLS access on a workload's own
threads after loading another libc. They require Linux x86-64, glibc's static
development libraries, and the static-loader CLI from PR #1067. No BPF program
or production callback implementation is loaded.

Build in the existing build directory:

```sh
cmake --build build --target bpftime-static-tls-dynamic bpftime-static-tls-static bpftime-static-tls-payload
```

Create a fresh private directory for each run. Hard-link the payload there as
`libbpftime-syscall-server.so`, change into that directory, and run the CLI's
`-i <directory> load <absolute-workload-path>` with either workload executable.
Invoke an installed hard link to the CLI in that private directory: build-tree
discovery takes precedence over `-i` when invoking the CLI under `build/`.
Its ancestors must be searchable by the test user. If using `build/`, place the
installed link seven directories below it to avoid the six-ancestor build scan.
Remove the temporary CLI and library links after exit so future builds replace
the sole binary outputs. Keep the diagnostic data listed below.
Use an unprivileged user and externally bound the process group with memory,
CPU and wall-time limits. Keep the output, exit status and `static-tls-report`.

The diagnostic library writes its callback address, constructor TLS value and
errno address into that report. Its existing server-entry-shaped function only
sets resident policy; it starts no server, worker or seccomp filter. The workload
calls the diagnostic callback on its main thread and one new pthread. It checks
the library's TLS value and preserves its own marker and errno. The addresses
are diagnostic output; distinct libc errno addresses alone do not fail the test.

Exit 0 means both callbacks observed the constructor's TLS value and preserved
the workload state. Exit 1 records a TLS/state mismatch; exit 3 means setup was
incomplete. Failures of `pthread_create` or `pthread_join` also return 3; that
status alone cannot identify injected TLS as their cause.
A signal is a real fixture failure. A successful dynamic control
does not establish static workload compatibility. This is a minimal module ABI
reproducer, not full agent, BPF-helper, signal, reentrancy or GC coverage.

Observed with CLI `5e05643f`: the dynamic workload exits 0; the static workload
exits 1. Its constructor reads `0x12345678`, while main-thread and pthread
callbacks both read 0. The workload's own marker and errno remain intact.

The targets are excluded from the default build because the static glibc
libraries are optional development dependencies. This diagnostic deliberately
keeps an unsupported callback result visible; it is not a runtime fix.
