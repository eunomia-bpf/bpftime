# Kernel and userspace probes sharing one map

An unmodified libbpf tool attaches two programs that update one hash map and
send one record per event through one perf event array:

- a kprobe on `do_unlinkat`, which stays in the kernel;
- a uprobe on libc `malloc`, which `bpftime_daemon` moves into bpftime.

The map key is the pid in the low 32 bits and the probe kind in the high 32
bits, so the loader prints both counters per process. Each record carries the
pid and the probe kind, and the loader counts them per process too:

```console
$ sudo build/daemon/bpftime_daemon &
$ sudo example/mixed-kernel-user/mixed
attached
$ sudo ~/.bpftime/bpftime start example/mixed-kernel-user/victim
pid 4242: malloc and unlink
```

The loader then prints lines like:

```
pid=4242 kernel unlinks: 31 user mallocs: 31 kernel records: 31 user records: 31
```

The unlinks were counted by the kernel kprobe and the mallocs by the uprobe
running in bpftime inside the victim, in the same kernel map (the daemon
gives bpftime a `KERNEL_USER` view of it). The user records were sent by the
uprobe in bpftime and reached the loader's perf buffer through the same kernel
perf event array as the kprobe's records. A process started without the
agent shows only kernel unlinks and kernel records, because the daemon took the uprobe out of
the kernel.

Build with `make` in this directory. The
[test-mixed-kernel-user](../../.github/workflows/test-mixed-kernel-user.yml)
workflow runs this check in CI with
[run_mixed_kernel_user.sh](../../.github/script/run_mixed_kernel_user.sh).
