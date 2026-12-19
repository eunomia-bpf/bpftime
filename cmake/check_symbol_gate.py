#!/usr/bin/env python3
"""Build-time gate: fail if a verified core object imports a banned symbol.

Usage: check_symbol_gate.py --nm <scanner> --stamp <file> "<basenames;...>" <objects...>
Only files carrying the ELF magic header are scanned with `<nm> -u`; a missing
scanner, nonzero exit, non-ELF object, or banned symbol fails the gate.
"""
import argparse
import os
import subprocess
import sys

BANNED = frozenset((
    "__cxa_throw", "__cxa_atexit", "_Znwm", "_Znam",
    "malloc", "calloc", "realloc", "free", "abort", "__assert_fail",
))
ELF_MAGIC = b"\x7fELF"  # a .o suffix alone cannot tell ELF from Mach-O


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nm", required=True, help="toolchain symbol scanner (CMAKE_NM)")
    ap.add_argument("--stamp", required=True, help="written only after every scan succeeds")
    ap.add_argument("expected", help="';'-joined gated object basenames")
    ap.add_argument("objects", nargs="+", help="built object paths (';'-joined groups allowed)")
    ns = ap.parse_args()
    missing = set(ns.expected.split(";"))
    errors = []
    for arg in ns.objects:
        for obj in arg.split(";"):  # CMake may pass each TARGET_OBJECTS group ';'-joined
            base = os.path.basename(obj)
            if base not in missing:
                continue
            missing.discard(base)
            with open(obj, "rb") as fp:  # verify format before invoking nm
                magic = fp.read(4)
            if magic != ELF_MAGIC:
                errors.append(f"not an ELF object: {obj}")
                continue
            try:  # missing tool or nonzero scanner exit both fail the gate
                out = subprocess.check_output([ns.nm, "-u", obj], text=True, stderr=subprocess.STDOUT)
            except (OSError, subprocess.CalledProcessError) as exc:
                errors.append(f"scanner failed on {obj}: {exc}")
                continue
            undef = {ln.split()[-1].partition("@")[0] for ln in out.splitlines() if ln.split()}
            bad = sorted(undef & BANNED)
            if bad:
                errors.append(f"{obj} imports banned symbol(s): {', '.join(bad)}")
    errors.extend(f"gated object missing from build: {m}" for m in sorted(missing))
    if errors:
        sys.stderr.write("symbol gate FAILED:\n" + "".join(f"  {e}\n" for e in errors))
        return 1
    if not os.path.exists(ns.stamp):  # create once; keep mtime stable on clean re-scans
        open(ns.stamp, "w").close()
    return 0


if __name__ == "__main__": sys.exit(main())
