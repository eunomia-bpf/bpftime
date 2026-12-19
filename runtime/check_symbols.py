#!/usr/bin/env python3
"""Reject panic/heap/exception symbols in the no_std static archive."""
import subprocess
import sys

# Exact undefined symbols proving panic/heap/unwind use. "abort" is matched
# exactly: compiler-builtins ships overflow helpers referencing a private
# compiler-rt abort hook (__compilerrt_abort_impl) that is never linked while
# overflow-checks is false (set in both Cargo profiles), whereas libc abort
# appears as plain "abort". Substring markers cover mangled C++ operators and
# Rust panicking.
EXACT = {
    "__bpftime_nostd_panic_forbidden",
    "malloc",
    "calloc",
    "realloc",
    "free",
    "abort",
}
SUBSTR = (
    "_Znwm",
    "_Znam",
    "__cxa_throw",
    "__cxa_atexit",
    "_Unwind_Resume",
    "panicking",
)

if len(sys.argv) != 2:
    sys.exit("usage: check_symbols.py <libbpftime_runtime_rs.a>")
out = subprocess.run(["nm", "-u", sys.argv[1]], text=True,
                     capture_output=True, check=True).stdout
undef = {tok for line in out.splitlines() for tok in line.split()[1:]}
bad = sorted(t for t in undef
             if t in EXACT or any(mark in t for mark in SUBSTR))
if bad:
    sys.exit("forbidden undefined symbols: " + ", ".join(bad))
print("PASS: no panic/heap/exception symbols in " + sys.argv[1])
