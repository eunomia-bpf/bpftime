# Attach-only remote host

Run the daemon as the user who owns the instrumented process. It creates a
local shared memory segment and reports its name in the authenticated
`hello` response. A target must already be configured to use that segment.
The daemon never starts a target or loads a client-supplied library.

## Access

The default endpoint is `127.0.0.1:49512`. Select a different endpoint with
`--bind` and `-p` or `--port`. `BPFTIME_REMOTE_PORT` takes precedence.
Use encrypted port forwarding to loopback across machines. The wire protocol
has no encryption. Every non-loopback address requires `--allow-any`, which
exposes the token and tracing data unless the network transport protects them.

Keep `BPFTIME_REMOTE_TOKEN` private. It must contain 64 hexadecimal digits.
Otherwise specify `--token-file PATH` or use `$HOME/.bpftime/remote.token`.
The daemon creates missing files with mode 0600 and accepts only regular
files owned by the effective user with no group or other permissions.
All token holders are trusted operators with access to the same event feed.
Only grant access to users trusted to supply tracing programs and read
process metadata and executable images under the daemon's identity.

## Frames

Each message contains two little-endian 32-bit lengths followed by a UTF-8
JSON object and a binary payload. Within five seconds, send `hello` or
`subscribe_events` with a string `token` and no payload. The first object
may occupy 4 KiB. Subsequent frames allow 1 MiB of JSON and 64 MiB of
binary data. At most 64 connections are active at once.

- `proc_check`, `proc_maps`, `fetch_elf` and its alias `synth_elf` read
  target metadata. Linux supplies the original executable bytes.
- `map_create`, `map_lookup`, `map_update`, `map_delete` and
  `map_get_next_key` use a binary key followed by any value. Per-CPU
  values use eight-byte strides for all possible CPUs. Iteration ends
  with `end: true` and an empty payload.
- `prog_load` translates the submitted `fd_map`. `perf_event_open`,
  `bpf_link_create` (also `perf_event_attach_bpf`), `perf_event_enable`
  and `perf_event_disable` operate on objects owned by the connection.
  `close_obj` and disconnect release those slots including dependent links.
- Use a separate authenticated `subscribe_events` connection to drain
  up to 64 events per poll. Each event includes `map_id` and `type`.
  `ringbuf` and `perf_event` carry bytes. A `perf_lost` event carries
  a `lost` count and an empty payload. Subscribers compete for records.

On macOS ARM64 the daemon synthesizes ELF symbols, unwind metadata and
static probe notes from Mach-O or universal binaries. Virtual paths under
`/bpftime-dyld` refer only to already loaded system images. The maps reader
uses `$XDG_RUNTIME_DIR/bpftime/maps-<pid>.txt` or the corresponding path
under `$HOME/.cache`. Snapshot production and live refresh on macOS remain
separate work.
