#!/usr/bin/env python3
"""Tiny QMP client.

    qmp.py SOCK '{"execute":"query-status"}' ['{...}' ...]

Sends qmp_capabilities, then each command in order. Prints one line per
command: "<ok|ERR> <ms> <json reply>". Exit code 1 if any command failed.
"""
import json
import socket
import sys
import time


def main():
    sock_path, cmds = sys.argv[1], sys.argv[2:]
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(sock_path)
    f = s.makefile("rw")

    def call(obj):
        f.write(json.dumps(obj) + "\n")
        f.flush()
        while True:  # skip async events
            r = json.loads(f.readline())
            if "return" in r or "error" in r:
                return r

    json.loads(f.readline())  # greeting
    call({"execute": "qmp_capabilities"})
    # CLOCK_MONOTONIC just before the first real command (python startup and
    # QMP handshake excluded, as a long-running controller would not pay them)
    print(f"t0 {time.monotonic_ns()}", flush=True)
    rc = 0
    for c in cmds:
        t0 = time.monotonic_ns()
        r = call(json.loads(c))
        ms = (time.monotonic_ns() - t0) / 1e6
        ok = "return" in r
        rc |= not ok
        print(f"{'ok' if ok else 'ERR'} {ms:.3f} {json.dumps(r)}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
