# Shared memory import and export

Build the runtime and JSON archives from the repository root, then run the example.

```sh
make release
cd example/libbpftime_example
make shm_example
./shm_example
cat example_shm.json
```

The example reads `ebpf.json`, exports the program definition to
`example_shm.json` and removes its shared memory segment. The output should
contain the same instructions under descriptor 3. Run `make clean` to remove
the executable and exported file.

For a complete direct map/program/load/attach/read/detach/release lifecycle,
see [runtime_library](../runtime_library/README.md).
