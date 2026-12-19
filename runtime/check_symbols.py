#!/usr/bin/env python3
"""Gate: bpftime_runtime_rs archive members have no panic/heap/exception
undefined symbols (panic-handler shim and compiler_builtins skipped)."""
import shutil
import subprocess
import sys
FORBIDDEN = ("__bpftime_nostd_panic_forbidden", "malloc", "calloc",
             "realloc", "free", "_Znwm", "_Znam", "__cxa_throw",
             "__cxa_atexit", "_Unwind_Resume", "abort", "core::panicking")
def find_nm():
    return (shutil.which("llvm-nm") or next(
        (shutil.which(f"llvm-nm-{v}") for v in range(21, 9, -1)
         if shutil.which(f"llvm-nm-{v}")), None)
        or shutil.which("nm"))
def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <staticlib>", file=sys.stderr)
        return 2
    # Some nm builds (e.g. BSD nm on macOS against newer LLVM objects) return
    # a non-zero status while still printing the symbol table; parse whatever
    # symbols were emitted and only fail when the table is unreadable.
    proc = subprocess.run([find_nm(), sys.argv[1]], text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if not proc.stdout.strip():
        print(f"error: could not read symbol table from {sys.argv[1]}",
              file=sys.stderr)
        return 2
    undef, defined, member = {}, {}, ""
    for line in proc.stdout.splitlines():
        if line.endswith(":"):
            member = line[:-1]
            undef[member], defined[member] = set(), set()
        elif line.split() and member:
            kind, token = line.split()[0], line.split()[-1]
            (undef if kind == "U" else defined)[member].add(token)
    bad = set()
    for name, symbols in undef.items():
        if not name.startswith("bpftime_runtime_rs"):
            continue
        if any("rust_begin_unwind" in t for t in defined[name]):
            continue
        bad.update(t for t in symbols if any(m in t for m in FORBIDDEN))
    if bad:
        print("forbidden undefined symbols:", ", ".join(sorted(bad)),
              file=sys.stderr)
        return 1
    print(f"PASS: {sys.argv[1]} code objects expose zero forbidden symbols")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
