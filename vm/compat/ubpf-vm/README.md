# ubpf-vm

A wrapper around ubpf to provide unified interface that bpftime could use. There are also some adaptors so we can use some features missing from ubpf
- Remap helper id to 0-63 since ubpf only support 64 helpers
- Patch lddw instructions when loading code

## Linux x86-64 JIT unwind images

The profiling session launcher creates a private directory (mode 0700, owned by
the target UID), then passes `BPFTIME_JIT_ELF_DIR=/absolute/session/directory`
only to the selected workload. Ordinary JIT compilation keeps its anonymous RX
mapping when this opt-in is absent. The session launcher owns artifact retention:
keep the directory while the workload runs and until the collector has stopped
and drained its final samples, then archive/remove that session directory.

The producer emits root-frame CFI at the instructions changing the native frame.
Cold compilation publishes `.text`, a matching RX `PT_LOAD`, and `.eh_frame` in
an owner-only regular ELF. The cached executable pointer retains uBPF's mapping
ownership. BPF local/helper calls collapse into the native caller frame.

Each session directory has exactly 64 possible exclusive artifact names, each
bounded to 4 MiB including ELF metadata: at most 256 MiB of logical file data,
plus bounded filesystem metadata. Concurrent processes use exclusive creation
against these same slots. Images survive VM teardown for collector drain. An
unavailable/full directory, oversized image, file limit or publication error
falls back to ordinary anonymous JIT execution. Profiling may have incomplete
stacks after that fallback; the workload keeps running. Retention uses these
fixed names rather than a GC thread, lock, cache or process-exit destructor.
Frida unwind metadata remains a separate producer concern.

Run `bpftime_ubpf_local_calls_test` for real mapped-image/native-caller,
file-limit fallback and full-session/retained-image coverage. Measurement modes
are `--benchmark 1` (or `4`) for opt-in publication and
`--benchmark-default 1` (or `4`) for ordinary JIT execution. Tests retain their
own named session directories as run evidence.
