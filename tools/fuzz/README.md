# Fuzz targets

Map operation fuzz replay runs directly in Rust (`replay_map_operations` in
`runtime/src/tests/maps/native.rs`) through the shared runtime map APIs for
both BPF helpers (`from_sys = false`) and intercepted `bpf()` syscalls
(`from_sys = true`).

## Map operation input layout

| Byte(s) | Meaning |
| ------- | ------- |
| 0 | map shape: hash, array, percpu hash, percpu array, LRU hash, queue, stack |
| 1 | key size, `1 + b % 64` (always 4 for arrays, 0 for queue/stack) |
| 2 | value size, `1 + b % 256` |
| 3 | max entries, `1 + b % 64` |
| 4 | creation flags: none, `BPF_F_RDONLY` or `BPF_F_WRONLY` |
| 5.. | operations, up to 256 per input |

Each operation byte holds the access origin (bit 7: syscall), the update/push
flags (bits 4-5: `BPF_ANY`, `BPF_NOEXIST`, `BPF_EXIST`, or the invalid value
3) and the opcode (low bits). It is followed by a key, plus a value when the
operation writes one. Keyed maps support update, lookup, delete,
get-next-key (from a key or from the start) and lookup-and-delete. Queue and
stack maps support push, pop, peek and lookup-and-delete. The flag bits only
reach update and push; the other operations take no flags and ignore them, so
invalid-flag coverage exists on those two paths only. Bytes past the end of
the input read as zero.

The map attributes stay inside the ranges the kernel accepts at
`BPF_MAP_CREATE`, so a failure points at a map backend and not at a missing
create-time check. Run the full replay through `syscall-server/test/runtime.sh`.
