#!/usr/bin/env python3
"""Link-time gate: libbpftime_runtime_rs.a must stay panic/heap/exception free."""
import os
import subprocess
import sys

# Plain substrings: Darwin prefixes symbols with a leading underscore, so word
# boundaries would hide _malloc / _abort there.
FORBIDDEN = [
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
]


def main(library: str) -> int:
    nm = os.environ.get("NM", "nm")
    out = subprocess.run(
        [nm, "-u", library], check=True, capture_output=True, text=True
    ).stdout
    hits = sorted({s.strip() for s in out.splitlines()
                   if any(p in s for p in FORBIDDEN)})
    if hits:
        print("FAIL: forbidden undefined symbols in " + library, file=sys.stderr)
        print("\n".join(hits), file=sys.stderr)
        return 1
    print("PASS: zero panic/heap/exception undefined symbols in " + library)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: check_symbols.py <static-library>", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1]))
