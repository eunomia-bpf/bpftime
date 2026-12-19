#!/usr/bin/env python3
"""Gate libbpftime_runtime_rs.a: the no_std runtime crate must pull in no
libc heap, unwinding, panic, or abort machinery. Plain substring matching
only (no regex). Usage: check_symbols.py <path-to-static-library>"""
import subprocess
import sys

FORBIDDEN = (
    "__bpftime_nostd_panic_forbidden",
    "malloc",
    "calloc",
    "realloc",
    "free",
    "_Znwm",
    "_Znam",
    "__cxa_throw",
    "__cxa_atexit",
    "_Unwind_Resume",
    "abort",
    "core::panicking",
)

if len(sys.argv) != 2:
    sys.exit("usage: check_symbols.py <static-library>")
out = subprocess.run(["nm", "-u", sys.argv[1]], text=True,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout
hits = sorted({sym.strip() for sym in out.splitlines()
               if any(bad in sym for bad in FORBIDDEN)})
if hits:
    print("FAIL: forbidden undefined symbols in " + sys.argv[1])
    print("\n".join(hits))
    sys.exit(1)
print("PASS: " + sys.argv[1] + " has 0 forbidden undefined symbols")
print(out, end="")
