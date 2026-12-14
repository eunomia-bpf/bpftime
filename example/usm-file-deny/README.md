# usm-file-deny

A file-open policy written like an LSM hook, enforced by bpftime inside the
traced process (#148). The program runs on `sys_enter_openat`, reads the path,
and, when the path is in the `denied_paths` map, makes the syscall fail with
`EPERM` through `bpf_override_return`. The loader fills the map with its
arguments (`/etc/passwd` by default) and prints how many opens were denied.

Paths are compared exactly, up to 63 bytes. The policy covers only processes
started with the bpftime agent; anything started without it is not affected,
so this is not system-wide enforcement like a kernel LSM.

## Run

Build with `make`, then start the loader:

```sh
bpftime load ./usm_file_deny            # or: ./usm_file_deny /etc/passwd /etc/shadow
```

and, in another terminal, the victim with syscall tracing:

```sh
bpftime start -s ./victim
```

The victim opens `/etc/passwd` and `/proc/self/stat` once a second:

```console
/etc/passwd: EPERM, /proc/self/stat: ok
```

Without the loader both opens succeed.
