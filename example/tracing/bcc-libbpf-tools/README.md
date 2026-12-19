# Upstream BCC `libbpf-tools` under bpftime

This example fetches the pinned official `iovisor/bcc` release tarball
(`v0.33.0`, `bcc-src-with-submodule.tar.gz`, SHA256
`7d190ba34a715f3909470bb2a4d5c43d9f07f67ea0928393259d932990b21f6c`) and builds
unmodified upstream `libbpf-tools` (`bashreadline`, `gethostlatency`,
`memleak`, `opensnoop`, `sigsnoop`) to run directly in userspace with `bpftime`.

`v0.33.0` is pinned because it bundles complete `libbpf`/`bpftool` submodules
and predates the kernel-only `bpf_getcwd`/`bpf_task_from_pid` additions in
`v0.34.0`, allowing both uprobe and syscall tracepoint tools to run unmodified.

## Build

Prerequisites: `clang`, `llvm-strip`, `curl` (or `wget`), `tar`, `libelf-dev`,
`zlib1g-dev`, and `libssl-dev` (for bpftool bootstrap).

```bash
make -C example/tracing/bcc-libbpf-tools
```

To build a subset or additional tools from the same pinned release tarball:

```bash
make -C example/tracing/bcc-libbpf-tools TOOLS="bashreadline gethostlatency memleak opensnoop sigsnoop"
```

## Run with bpftime

```bash
# Uprobe tools (no syscall rewriting needed)
bpftime load ./example/tracing/bcc-libbpf-tools/bashreadline
bpftime start /bin/bash

bpftime load ./example/tracing/bcc-libbpf-tools/gethostlatency
bpftime start getent ahosts localhost

bpftime load ./example/tracing/bcc-libbpf-tools/memleak -p 1 1
bpftime start getent ahosts localhost

# Syscall tracepoint tools (`bpftime start -s`)
bpftime load ./example/tracing/bcc-libbpf-tools/opensnoop
bpftime start -s cat /etc/hostname

bpftime load ./example/tracing/bcc-libbpf-tools/sigsnoop -k
bpftime start -s /bin/kill -0 1
```
