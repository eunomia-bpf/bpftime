# bpftime-remote-host

Attach-only cross-platform target daemon for bpftime's generic cross-machine
control plane. It runs on a remote Linux or macOS host, owns the local bpftime
shared-memory segment, and serves length-prefixed TCP frames while the data
plane (agent, shared memory, JIT, maps and ring buffer) stays local to the
target. Process launching is out of scope.

## Wire protocol

Each frame is an 8-byte little-endian header (`uint32_t json_len`,
`uint32_t blob_len`) followed by a UTF-8 JSON object and an optional binary
blob. Operations: `hello`, `proc_check`, `proc_maps`, `fetch_elf` (alias
`synth_elf`), `map_{create,lookup,update,delete,get_next_key}`, `prog_load`,
`perf_event_{open,enable,disable}`, `bpf_link_create`, `close_obj`, and
`subscribe_events` (bounded to 64 events per poll slice). Event frames use
`type` `ringbuf` or `perf_event` with the record payload as the blob; a
`PERF_RECORD_LOST` ring record is reported as a blob-less `perf_lost` event
with the dropped-record count in its `lost` field.

## Security

- Binds `127.0.0.1` by default; `0.0.0.0` is refused unless `--allow-any`.
- Frame lengths are bounded before allocation: at most 4 KiB JSON and zero
  blob bytes pre-auth; 1 MiB JSON and 64 MiB blob post-auth. Malformed frames
  close the session.
- A 256-bit (64 hex character) token is required on the first frame of every
  connection (`hello` or `subscribe_events`), verified in constant time. It
  comes from `BPFTIME_REMOTE_TOKEN`, `--token-file`, or
  `$HOME/.bpftime/remote.token` (auto-created at mode `0600`).
- Unauthenticated peers get a 5-second receive timeout; concurrent connections
  are capped at 64, over-cap peers are rejected and closed.
- `close_obj` and disconnect cleanup only touch ids the session still owns, so
  an id reused by another connection is never closed.

## Platform backends

- **Linux** (`remote_host.cpp`): `/proc/<pid>/{exe,comm,status,maps}`, on-disk
  ELF fetch, and live agent IPC `"refresh "` notifications.
- **macOS** (`darwin_target.cpp`): Mach-O/Fat/dyld symbol and DOF reader plus
  EM_AARCH64 stub-ELF synthesis (`.eh_frame`, `.note.stapsdt`) served through
  `fetch_elf`. `proc_maps` reads a per-user dyld snapshot from
  `$XDG_RUNTIME_DIR/bpftime/` or `$HOME/.cache/bpftime/`, never a
  world-writable `/tmp` path; the snapshot producer and refresh channel are
  follow-up work, so `platform_refresh_agent()` is a no-op on macOS.

## Usage

```
bpftime-remote-host [-p|--port 49512] [--bind 127.0.0.1]
                    [--token-file PATH] [--allow-any]
```
