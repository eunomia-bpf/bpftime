#!/usr/bin/env python3
"""Talk to a running bpftime agent over its IPC socket (no ptrace, no Frida).

    agentctl.py <pid> detach|status|refresh

The agent (LD_PRELOADed by `bpftime start`, or Frida-injected) listens on the
abstract unix socket "\\0bpftime-agent-<pid>" (runtime/include/bpftime_agent_ipc.hpp).
"refresh" makes it drop its attach links and re-instantiate every program it
finds in bpftime shared memory (runtime/agent/agent.cpp refresh_attach_session).
Prints the agent's reply and the IPC round-trip time (excludes python startup);
exit 1 unless the reply starts with "ok".
"""
import socket
import time
import sys

pid, cmd = sys.argv[1], sys.argv[2]
req = "refresh force_reinit=1" if cmd == "refresh" else cmd
t0 = time.monotonic_ns()
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(5)
s.connect("\0bpftime-agent-" + pid)
s.sendall(req.encode())
s.shutdown(socket.SHUT_WR)
resp = b""
while True:
    b = s.recv(4096)
    if not b:
        break
    resp += b
r = resp.decode(errors="replace").strip()
print(f"{r}  ({cmd} ipc {(time.monotonic_ns() - t0) / 1e6:.2f} ms)")
sys.exit(0 if r.startswith("ok") else 1)
