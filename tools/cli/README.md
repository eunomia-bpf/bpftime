# Command-line launcher

On Linux x86-64, `bpftime load COMMAND ...` uses stopped-spawn injection for
static ELF executables without `PT_INTERP` (dynamic executables keep
`LD_PRELOAD`). The syscall-server must export `bpftime_syscall_server_main`;
otherwise the child falls back to ordinary startup.

The launcher reuses the embedded `frida_bootstrap.c` to `dlopen` the server via
the injected libc, preserves `fs_base` (TCB), sets the injected libc's
`__environ`, and runs `bpftime_syscall_server_main` on the startup thread before
detaching ptrace. `LD_PRELOAD` is omitted so server `unsetenv` does not compact
`envp` before static libc reads `auxv`; `BPFTIME_GO_SECCOMP=1` is set and
logging stays silent unless configured.

## Host process contract

- Injects only its own child; `argv`/`envp` are prepared in the parent before `fork`.
- Validates ELFs with libelf and resolves symbols only within matching device/inode or in-segment anonymous BSS mappings with required permissions.
- Restores registers, XSAVE state, return trap, and scratch word on both success and failure, forwarding the child's real exit status.
- Applies to `load` only (not static workload callbacks in `start`); collector limits such as inherited memlock still apply.
