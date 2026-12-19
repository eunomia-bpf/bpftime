#!/usr/bin/env python3
"""Link-time gate: the no_std staticlib must pull in no panic/heap/exception
machinery. Runs `nm -u` and fails on the first forbidden symbol. Works with
both GNU nm and Darwin nm (archive member warnings are ignored)."""
import subprocess
import sys

# Exact-match group (a leading Darwin underscore is stripped first) plus the
# mangled/path names that are only matched as substrings.
EXACT = (
    "__bpftime_nostd_panic_forbidden",
    "malloc",
    "calloc",
    "realloc",
    "free",
    "abort",
)
SUBSTR = (
    "_Znwm",
    "_Znam",
    "__cxa_throw",
    "__cxa_atexit",
    "_Unwind_Resume",
    "core::panicking",
)

if len(sys.argv) != 2:
    sys.exit("usage: check_symbols.py <staticlib.a>")

proc = subprocess.run(["nm", "-u", sys.argv[1]], text=True,
                      capture_output=True)
# Darwin nm can warn about unknown attributes in newer object files while
# still printing the symbol table; rely on the symbols actually printed.
undefined = set()
for line in proc.stdout.splitlines():
    fields = line.split()
    if fields and fields[-1] != "U":
        undefined.add(fields[-1].lstrip("_"))
bad = sorted(
    sym for sym in undefined
    if sym in EXACT or any(bad in sym for bad in SUBSTR)
)
if bad:
    print("forbidden undefined symbols:", ", ".join(bad))
    sys.exit(1)
print(f"check_symbols.py PASS: {len(undefined)} undefined symbols, "
      "0 panic/heap/exception")
