# ubpf-vm

A wrapper around ubpf to provide unified interface that bpftime could use. There are also some adaptors so we can use some features missing from ubpf
- Remap helper id to 0-63 since ubpf only support 64 helpers
- Patch lddw instructions when loading code

## Native unwind visibility (proposal)

The x86-64 uBPF JIT executes an anonymous RX mapping. An external native
unwinder needs both a discoverable code image and rules for recovering the
caller across its generated frames. Retained OpenTelemetry profiler samples
reach helper-call return addresses inside this mapping and end with error4012;
the local return words are validated, while full caller recovery remains open.

The proposed bpftime integration publishes the executed code as an ordinary
ELF-backed RX mapping with matching load offsets and instruction-accurate
`.eh_frame` data. Compilation produces the unwind rules alongside the native
stack operations, including helper calls, local calls and retpolines. Artifact
publication finishes before probe activation; file ownership, stable identity
and retention through trace drain belong to the session lifetime. Runtime
callbacks retain their current execution path and the host safety contract.

This is a design-stage direction requiring recorded maintainer agreement for
the code-publication lifecycle and producer metadata interface. Acceptance
requires the unchanged profiler to recover the known callers through generated
uBPF frames as an unprivileged user. Frida trampoline unwind metadata and stack
snapshot capacity remain separate requirements for complete instrumented stacks.
