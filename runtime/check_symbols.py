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
# Undefined symbol type letters in GNU and BSD nm output.
UNDEF_TYPES = {"U", "w", "v", "W", "V"}

if len(sys.argv) != 2:
    sys.exit("usage: check_symbols.py <libbpftime_runtime_rs.a>")
# BSD nm (macOS) exits non-zero when archive members carry no symbols, so the
# return code is not authoritative; parse the lines and only fail on a missing
# binary or an actual forbidden symbol.
proc = subprocess.run(["nm", "-u", sys.argv[1]], text=True, capture_output=True)
if proc.returncode != 0 and not proc.stdout.strip():
    sys.exit("nm could not read the archive: " + proc.stderr.strip())

undef = set()
for line in proc.stdout.splitlines():
    tokens = line.split()
    # GNU: "                 U memcpy"; BSD: "                 U _memcpy".
    # Archive member headers ("lib.a(member.o):") have no type letter and
    # are skipped.
    if len(tokens) >= 2 and tokens[0] in UNDEF_TYPES:
        undef.update(tokens[1:])


def names(symbol):
    # macOS prefixes C symbols with one leading underscore.
    yield symbol
    if symbol.startswith("_"):
        yield symbol[1:]


bad = sorted(
    symbol
    for symbol in undef
    if any(name in EXACT or any(mark in name for mark in SUBSTR)
           for name in names(symbol))
)
if bad:
    sys.exit("forbidden undefined symbols: " + ", ".join(bad))
print("PASS: no panic/heap/exception symbols in " + sys.argv[1])
