#!/usr/bin/env python3
"""Run real stopped-spawn injection, including recovery from an entry fault."""
import os
from pathlib import Path
import subprocess
import signal
import selectors
import sys
import time


def main():
    cli, client, server, fault = map(lambda s: Path(s).resolve(), sys.argv[1:])
    logs = Path.cwd() / "static-loader-test-logs" / f"{time.time_ns()}-{os.getpid()}"
    logs.mkdir(parents=True)
    malformed = logs / "malformed"
    malformed.mkdir()
    (malformed / "libbpftime-syscall-server.so").write_bytes(b"invalid ELF\n")
    special = logs / "special"
    special.mkdir()
    os.mkfifo(special / "libbpftime-syscall-server.so", 0o644)
    # Exercise installed-library selection without copying the CLI build. Its
    # normal build-tree discovery takes precedence over -i near the build root.
    installed = logs.joinpath(*(["installed"] * 7))
    installed.mkdir(parents=True)
    launcher = installed / "bpftime"
    os.link(cli, launcher)
    prefix = (["setpriv", "--reuid=1001", "--regid=1001", "--clear-groups"]
              if os.geteuid() == 0 else [])
    cases = [
        ("static-bpf", server.parent, [str(client), "map"], 37, "STATIC_CLIENT_PASS", None),
        ("entry-fault", fault.parent, [str(client), "plain"], 37, "STATIC_CLIENT_PASS",
         "static loader entry did not return normally"),
        ("malformed-library", malformed, [str(client), "plain"], 37, "STATIC_CLIENT_PASS",
         "using ordinary startup"),
        ("special-library", special, [str(client), "plain"], 37, "STATIC_CLIENT_PASS",
         "using ordinary startup"),
        ("default-silence", server.parent, [str(client), "plain"], 37, "STATIC_CLIENT_PASS", None),
        ("target-signal", server.parent, [str(client), "term"], 143, "STATIC_CLIENT_PASS", None),
        ("forward-interrupt", server.parent, [str(client), "wait"], 130, "STATIC_CLIENT_PASS", None),
        ("dynamic", server.parent, ["/bin/sh", "-c", "printf DYNAMIC_CLIENT_PASS; exit 37"],
         37, "DYNAMIC_CLIENT_PASS", None),
    ]
    failures = 0
    for name, install, command, expected, marker, diagnostic in cases:
        shm = f"bpftime-static-loader-{os.getpid()}-{name}"
        env = dict(os.environ, BPFTIME_GLOBAL_SHM_NAME=shm,
                   BPFTIME_SHM_MEMORY_MB="8", BPFTIME_LOG_OUTPUT="console")
        env.pop("LD_PRELOAD", None)
        env.pop("BPFTIME_GO_SECCOMP", None)
        if name == "default-silence":
            env.pop("BPFTIME_LOG_OUTPUT", None)
        args = prefix + [str(launcher), "-i", str(install), "load"] + command
        result = subprocess.Popen(args, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            initial = b""
            if name == "forward-interrupt":
                with selectors.DefaultSelector() as ready:
                    ready.register(result.stdout, selectors.EVENT_READ)
                    deadline = time.monotonic() + 10
                    while marker.encode() not in initial and time.monotonic() < deadline:
                        if ready.select(max(0, deadline - time.monotonic())):
                            chunk = os.read(result.stdout.fileno(), 65536)
                            if not chunk:
                                break
                            initial += chunk
                if marker.encode() in initial:
                    os.kill(result.pid, signal.SIGINT)
            try:
                output, _ = result.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(result.pid, signal.SIGKILL)
                output, _ = result.communicate()
            output = initial.decode(errors="replace") + output
            (logs / f"{name}.log").write_text(output + f"\nEXIT={result.returncode}\n")
            ok = result.returncode == expected and marker in output
            ok &= diagnostic is None or diagnostic in output
            if name == "default-silence":
                ok &= output == marker + "\n"
            if not ok:
                failures += 1
                print(f"FAIL {name}: expected {expected}, got {result.returncode}\n{output}")
            else:
                print(f"PASS {name}")
        finally:
            try:
                os.killpg(result.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            for segment in Path("/dev/shm").glob(shm + "*"):
                segment.unlink()
    print(f"Logs: {logs}")
    launcher.unlink()
    return int(failures != 0)


if __name__ == "__main__":
    sys.exit(main())
