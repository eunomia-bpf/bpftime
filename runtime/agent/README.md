# Agent

## Explicit pending-link activation

`bpftime attach --pending PID` requests one incremental scan in an existing
agent session. This supports a PID-restricted uprobe registered after its DSO
is already mapped. The existing Frida control route carries `attach_pending`;
the loaded agent retains its preload mode and current links. This cold request
uses the detach mutex with try-lock and the existing idempotent pending-handler
scan. Busy or unavailable sessions skip the request. Callers arrange another
explicit request after contention or publication races.

The request creates zero IPC workers and leaves full session refresh commands
with their existing behavior. The command uses the platform's existing Frida
injection permissions. Workload-parent automation and acknowledgement remain
separate work; collectors currently require an explicit activation request.
