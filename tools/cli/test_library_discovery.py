#!/usr/bin/env python3
"""Library lookup must handle EACCES after an inherited-cwd privilege drop."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    cli, server = (Path(p).resolve() for p in sys.argv[1:])
    logs = Path.cwd() / "library-discovery-test-logs" / str(time.time_ns())
    private = logs / "private"
    private.mkdir(parents=True, mode=0o700)
    aliases = []
    for parent in (private, logs / "public"):
        leaf = parent.joinpath(*(["installed"] * 7))
        leaf.mkdir(parents=True)
        alias = leaf / "bpftime"
        os.link(cli, alias)  # Same build inode, no executable copy.
        aliases.append(alias)
    root = os.geteuid() == 0
    prefix = ["setpriv", "--reuid=1001", "--regid=1001", "--clear-groups"] if root else []
    failures = 0
    try:
        for name, alias, install, expected in (
            ("inaccessible-probe", aliases[0], server.parent, 37),
            ("inaccessible-install", aliases[1], private, 1),
        ):
            shm = f"bpftime-library-discovery-{os.getpid()}-{name}"
            env = dict(os.environ, BPFTIME_GLOBAL_SHM_NAME=shm,
                       BPFTIME_SHM_MEMORY_MB="8", BPFTIME_LOG_OUTPUT="console")
            env.pop("LD_PRELOAD", None)
            env.pop("BPFTIME_GO_SECCOMP", None)
            args = prefix + ["./bpftime", "-i", str(install), "load", "/bin/sh",
                             "-c", "printf LIBRARY_DISCOVERY_PASS; exit 37"]
            result = subprocess.Popen(
                args, cwd=alias.parent, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, start_new_session=True,
                preexec_fn=None if root else lambda: os.chmod(private, 0))
            try:
                try:
                    output, _ = result.communicate(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(result.pid, signal.SIGKILL)
                    output, _ = result.communicate()
                (logs / f"{name}.log").write_text(output + f"\nEXIT={result.returncode}\n")
                marker = "LIBRARY_DISCOVERY_PASS" if expected == 37 else "Library not found"
                ok = result.returncode == expected and marker in output
                print(f"{'PASS' if ok else 'FAIL'} {name}: exit {result.returncode}")
                if not ok:
                    print(output)
                    failures += 1
            finally:
                try:
                    os.killpg(result.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                os.chmod(private, 0o700)
                for segment in Path("/dev/shm").glob(shm + "*"):
                    segment.unlink()
    finally:
        os.chmod(private, 0o700)
        for alias in aliases:
            alias.unlink()
    print(f"Logs: {logs}")
    return int(failures != 0)


if __name__ == "__main__":
    sys.exit(main())
