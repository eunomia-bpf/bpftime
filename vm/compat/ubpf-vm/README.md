# ubpf-vm

A wrapper around ubpf to provide unified interface that bpftime could use. There are also some adaptors so we can use some features missing from ubpf
- Remap helper id to 0-63 since ubpf only support 64 helpers
- Patch lddw instructions when loading code

## Linux x86-64 JIT unwind images

The native producer emits frame transitions at the instructions that change the
root native frame. During cold compilation the wrapper publishes an owner-only
regular ELF file in `/tmp/bpftime-jit-XXXXXX`, containing `.text`, a matching RX
`PT_LOAD`, and `.eh_frame`. Publication finishes before uBPF returns its cached
executable pointer. A publication failure returns the normal compile error.
The native RBP-based CFA recovers the native caller across BPF local calls and
helper calls; internal BPF frames collapse into that native frame.

uBPF owns the RX mapping and releases it with the VM. The ELF file survives VM
teardown so asynchronous collectors can drain samples and read its CFI. The
session owner removes these files after collector drain. This adds file creation,
writes and one mapping to cold compilation; execution uses the original native
instructions. Frida trampoline unwind metadata is a separate producer concern.

Run `bpftime_ubpf_local_calls_test` for the mapped-image/native-caller regression,
and `bpftime_ubpf_local_calls_test --benchmark 1` (or `4`) for cold compilation
and warm execution measurements.
