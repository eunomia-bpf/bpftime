# Command-line launcher

On Linux x86-64, `bpftime load COMMAND ...` selects library injection for an ELF
executable without `PT_INTERP`. Dynamic executables keep the preload launcher.
The injected syscall-server must provide `bpftime_syscall_server_main` (the
deferred-start entry); a mismatched library leaves the application on its
ordinary startup path.

The static launcher uses the existing Frida injector on its own stopped-spawn
child. It preserves the bootstrap's injected-libc thread pointer and initializes
that libc's environment before calling the server entry on the original startup
thread. The server creates its existing notification workers before installing
the main thread's filter. Later application threads inherit the filter. Ptrace
detaches before the original executable entry; syscall handling stays inside
the injected server.

The static child receives `BPFTIME_GO_SECCOMP=1` and no `LD_PRELOAD` request.
The server removes preload requests during initialization; compacting the
original environment table before a static libc reads the following auxiliary
vector would corrupt its startup. The launcher prepares this environment
before `execve`.
The injected server uses a silent sink unless a log destination was selected.

## Host process contract

- Injection is limited to the child created by this launch operation. It does
  not attach to an existing PID.
- ELF inspection uses libelf. Remote symbol addresses must match the inspected
  device/inode and lie in mapped regions with the required permissions. Initial
  stack and executable entry extents are checked before startup state is changed.
- The launcher saves general registers and the complete kernel-reported x86
  extended register set. Its return trap, scratch word and register state are
  restored before detaching. Startup errors take the same restoration path;
  the launcher forwards the application's actual exit status.
- The forked child only requests tracing and calls `execve`; argument and
  environment storage is prepared in the parent. A tracing denial leaves the
  child running ordinary startup.

Static workload callbacks have a separate TLS and signal-preservation contract.
This launcher changes `load`; it does not enable static workload callbacks in
`start`. Collector requirements such as the inherited memlock hard limit still
apply.
