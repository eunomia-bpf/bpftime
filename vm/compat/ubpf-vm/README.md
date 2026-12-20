# uBPF backend

This target builds the upstream uBPF library. The [Rust adapter](../../vm-core/src/ubpf.rs)
calls it through the C ABI. During loading, [the patcher](../../vm-core/src/patch.rs)
maps public helper IDs to slots 1–63 and resolves LDDW instructions without
modifying the caller's program.
