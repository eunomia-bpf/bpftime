# Shared memory snapshot

Build the static library with BPFTIME_BUILD_STATIC_LIB enabled. From this
directory, build the shm_example target and run ./shm_example. It imports
ebpf.json, writes example_shm.json and removes the shared segment. A failed
import or export produces a nonzero exit status.

The default library directory is ~/.bpftime. For a local build, set
LDFLAGS to -L../../build -L../../build/libbpf when building the example.

For a complete direct map/program/load/attach/read/detach/release lifecycle,
see [runtime_library](../runtime_library/README.md).
