#!/usr/bin/env python3
"""A terminated launcher forwards the signal and waits for its real child."""
import os
from pathlib import Path
import resource
import selectors
import signal
import subprocess
import sys
import time


def limit_child():
    resource.setrlimit(resource.RLIMIT_AS, (1024 ** 3, 1024 ** 3))
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))


def main():
    cli, server = map(Path, sys.argv[1:])
    logs = Path.cwd() / "signal-forward-test-logs" / f"{time.time_ns()}-{os.getpid()}"
    logs.mkdir(parents=True)
    prefix = (["setpriv", "--reuid=1001", "--regid=1001", "--clear-groups"]
              if os.geteuid() == 0 else [])
    failures = 0
    for name, trap, expected in [("default", "", 143),
                                 ("handled", "trap 'exit 37' TERM; ", 37)]:
        shm = f"bpftime-cli-term-{os.getpid()}-{name}"
        env = dict(os.environ, BPFTIME_GLOBAL_SHM_NAME=shm,
                   BPFTIME_SHM_MEMORY_MB="8", BPFTIME_LOG_OUTPUT="console",
                   SPDLOG_LEVEL="off")
        env.pop("LD_PRELOAD", None)
        env.pop("BPFTIME_GO_SECCOMP", None)
        script = trap + "printf 'TERM_READY\\n'; while :; do :; done"
        child = subprocess.Popen(prefix + [str(cli), "-i", str(server.parent),
                                 "load", "/bin/sh", "-c", script], env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 start_new_session=True, preexec_fn=limit_child)
        output = b""
        try:
            with selectors.DefaultSelector() as ready:
                ready.register(child.stdout, selectors.EVENT_READ)
                deadline = time.monotonic() + 10
                while b"TERM_READY\n" not in output and time.monotonic() < deadline:
                    if ready.select(max(0, deadline - time.monotonic())):
                        chunk = os.read(child.stdout.fileno(), 65536)
                        if not chunk:
                            break
                        output += chunk
            if b"TERM_READY\n" in output:
                os.kill(child.pid, signal.SIGTERM)
                child.wait(timeout=3)
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            tail, _ = child.communicate(timeout=3)
            output += tail
            (logs / f"{name}.log").write_bytes(
                output + f"\nEXIT={child.returncode}\n".encode())
            for segment in Path("/dev/shm").glob(shm + "*"):
                segment.unlink()
        ok = child.returncode == expected and b"TERM_READY\n" in output
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: expected {expected}, got {child.returncode}")
    print(f"Logs: {logs}")
    return int(failures != 0)


if __name__ == "__main__":
    sys.exit(main())
