# bpftimetool

Command-line tool for inspecting and managing bpftime shared memory state.

## Installation

After building bpftime, the tool is available at:
```bash
~/.bpftime/bpftimetool
# Or add to PATH
export PATH=$PATH:~/.bpftime/
```

## Command Reference

All commands accept `--help`. Command-line syntax and numeric validation errors
produce a diagnostic and exit status 1 before accessing shared memory.
Validation of JSON contents and runtime objects remains part of command execution.
File descriptors and program IDs must be decimal integers in 0..INT_MAX;
repeat counts and CUDA counts/dimensions must be in 1..INT_MAX. A leading
`+` or whitespace before a number remains accepted; trailing characters,
including whitespace, are rejected.

The documented `run ... repeat N type RUN_TYPE` syntax remains supported.
`--repeat N`, `--repeat=N`, `--type RUN_TYPE` and `--type=RUN_TYPE` are also
accepted, and the two options may appear in either order. Repeated options
are rejected, including mixtures such as `repeat 2 --repeat 3`; repeated
`type` no longer silently overwrites the earlier value. The default remains
one JIT execution.

Use a relative path such as `./-input.bin` or `./--help` for filenames
that start with a dash.

### load - Load One JSON Object

```bash
bpftimetool load <fd> <JSON>
```

Load one JSON-encoded handler at the specified descriptor. Quote the JSON
as one shell argument. This differs from `import`, which reads a JSON file.

### export - Dump Shared Memory to JSON

Export all eBPF objects (programs, maps, links) from shared memory to a JSON file:

```bash
bpftimetool export <filename>
```

The JSON file contains:
- eBPF program bytecode and metadata
- Map definitions and attributes
- Perf event attachments
- Handler file descriptors

### import - Load JSON into Shared Memory

Import eBPF objects from a JSON file into bpftime shared memory:

```bash
bpftimetool import <filename>
```

Quiesce readers and writers before importing. Occupied descriptors fail the
import. Definitions and links are restored, while map contents and live
queues are omitted.

### run - Execute and Benchmark Programs

Run an eBPF program from shared memory with performance measurement:

```bash
bpftimetool run <id> <data_file> [repeat N] [type RUN_TYPE]

Arguments:
  id          Program ID in shared memory
  data_file   Input data file (program context)

Options:
  repeat N           Run N times and report average (default: 1)
  type RUN_TYPE      Execution mode: JIT | AOT | INTERPRET (default: JIT)
```

**Examples:**
```bash
# Run program once with JIT
bpftimetool run 4 input.bin

# Benchmark with 10000 iterations
bpftimetool run 4 input.bin repeat 10000

# Compare execution modes
bpftimetool run 4 input.bin repeat 1000 type JIT
bpftimetool run 4 input.bin repeat 1000 type AOT
bpftimetool run 4 input.bin repeat 1000 type INTERPRET
```

**Output:**
```console
Running eBPF program with id 4 and data in file input.bin
Repeat N: 10000 with run type JIT
Time taken: 1250 ns
Return value: 0
```

**Execution modes:**
- `JIT`: LLVM JIT compilation (fast compilation, good performance)
- `AOT`: Pre-compiled native code (best performance, requires prior compilation)
- `INTERPRET`: Bytecode interpreter (slowest, no compilation overhead)

### run-on-cuda - Execute a CUDA Program

Available only in CUDA-enabled builds:

```bash
bpftimetool run-on-cuda <program> [count [gridX gridY gridZ blockX blockY blockZ]]
```

The default count is 1. Supply all six dimensions or none; omitted dimensions
retain the runtime's existing launch configuration. Invalid counts and dimensions
are rejected instead of being partially converted with `atoi`.

### remove - Clean Up Shared Memory

Remove bpftime shared memory segments system-wide:

```bash
bpftimetool remove
```

**Warning:** This destroys all loaded eBPF programs, maps, and state for all processes using bpftime.

To remove a single program instead, pass its id (see `bpftimetool export`):

```bash
bpftimetool remove --prog 4
```

This also removes the program's links and the perf events they attach to; maps
stay. Program ids are the loader's file descriptors, so it refuses while a
bpftime loader is still running. Agents that already attached the program keep
running it until they restart.

## Round-trip example

Quiesce any other users of the segment first. Use a separate segment for
the restored definitions to avoid overwriting live state.

```bash
bpftimetool export snapshot.json
export BPFTIME_GLOBAL_SHM_NAME=bpftime-restore-$$
bpftimetool import snapshot.json
jq 'to_entries[] | select(.value.type=="bpf_prog_handler")' snapshot.json
```

## JSON Format

The root object maps decimal file descriptors to handler definitions.
An empty registry exports as `null`. Import also accepts `{}` and older
programs with `attach_fds`, which become explicit links.

A minimal import that returns 42 when run with program ID 4 is

```json
{
  "4": {
    "type": "bpf_prog_handler",
    "name": "answer",
    "attr": { "type": 1, "cnt": 2, "insns": "b70000002a0000009500000000000000" }
  }
}
```

### Handler Types

- **bpf_map_handler**: eBPF maps (hash, array, ringbuf, etc.)
- **bpf_prog_handler**: eBPF programs with bytecode
- **bpf_perf_event_handler**: Uprobe/kprobe/tracepoint attachments
- **bpf_link_handler**: BPF links connecting programs to hooks

## Environment Variables

`BPFTIME_GLOBAL_SHM_NAME` selects the shared segment for all commands.
Use the same name for the producer and the client.

Logs are silent unless you set `BPFTIME_LOG_OUTPUT` to `console` (stderr)
or a file path. Set `SPDLOG_LEVEL` to filter by minimum severity, for example
`info` or `warn`. If `SPDLOG_LEVEL` is unset or empty, `BPFTIME_LOG_LEVEL` applies.

## Troubleshooting

**Q: "Global shm not found" error**
A: No bpftime processes are running. Start a process with bpftime first:
```bash
LD_PRELOAD=~/.bpftime/libbpftime-syscall-server.so your_program
```

**Q: "Invalid id not exist" when running**
A: Use `export` to see available program IDs. The ID may have been destroyed or never created.

**Q: "AOT instructions not found" error**
A: The program hasn't been AOT-compiled yet. Run `bpftime-aot compile` first.

**Q: JSON import fails**
A: Ensure the JSON format matches the expected schema. Use `export` to see correct format.

## See Also

- [bpftime-aot](https://github.com/eunomia-bpf/bpftime/tree/master/tools/aot) - AOT compiler for eBPF programs
- [bpftime documentation](https://github.com/eunomia-bpf/bpftime) - Main project documentation
- [Shared memory architecture](https://github.com/eunomia-bpf/bpftime/blob/master/runtime/include/bpftime_shm.h) - Implementation details
