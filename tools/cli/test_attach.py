#!/usr/bin/env python3
"""Attach the agent to a running process and check that its entry ran.

Usage: test_attach.py <bpftime CLI> <libbpftime-agent.so>
"""
import os
from pathlib import Path
import subprocess
import sys


def main():
    cli, agent = map(lambda s: Path(s).resolve(), sys.argv[1:])
    shm = f"bpftime-cli-attach-{os.getpid()}"
    env = dict(os.environ, BPFTIME_LOG_OUTPUT="console",
               BPFTIME_GLOBAL_SHM_NAME=shm)
    env.pop("LD_PRELOAD", None)
    # The target is a child of the attaching CLI, which ptrace_scope 1
    # allows without CAP_SYS_PTRACE.
    result = subprocess.run(
        ["sh", "-c", 'sleep 3 & exec "$0" -i "$1" attach "$!"',
         str(cli), str(agent.parent)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=60)
    # The output ends when the target exits. No server created the session,
    # so an agent whose entry ran reports the missing shared memory.
    print(result.stdout)
    if result.returncode != 0 or \
            "Unable to initialize shared memory" not in result.stdout:
        sys.exit(f"FAIL: attach exited {result.returncode}")
    print("PASS: attach ran the agent entry")


if __name__ == "__main__":
    main()
