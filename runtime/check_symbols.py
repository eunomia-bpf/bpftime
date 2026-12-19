#!/usr/bin/env python3
"""Link-time gate: the no_std Rust staticlib must pull in none of the panic,
heap allocator, or C++ exception symbols that violate the runtime redlines.

The archive is read with binutils/LLVM ``nm``. CMake passes the exact scanner
through the ``NM`` environment variable (a cross ``nm``/``llvm-nm`` on cross
builds); it is honored first and falls back to PATH discovery. GNU ``nm -u``
exits cleanly, while Darwin's ``nm`` can report object-attribute diagnostics
for newer compiler-builtins members and still print every undefined symbol, so
the return code is treated as advisory: a run only counts when it yields ``U``
lines, falling back to a full symbol table or another nm implementation. Plain
names compare as exact nm tokens (no regex), so compiler-builtins' internal
__compilerrt_abort_impl does not count as libc abort; Mach-O's leading
underscore is normalized for the portable names. If no scanner yields a single
readable symbol the gate cannot reach a verdict and fails closed with a
nonzero exit."""
import os
import shutil
import subprocess
import sys

# Portable names that appear verbatim on ELF and with a leading '_' on Mach-O.
PLAIN_FORBIDDEN = frozenset((
    "__bpftime_nostd_panic_forbidden", "malloc", "calloc", "realloc", "free",
    "abort",
))
# Itanium C++ ABI symbols only present on ELF targets.
ITANIUM_FORBIDDEN = frozenset(("_Znwm", "_Znam", "_ZdlPv", "__cxa_throw",
                               "__cxa_atexit", "_Unwind_Resume"))


def _nm_tools():
    """NM scanners to try, honoring CMake's $NM first, then PATH discovery."""
    tools = []
    env_nm = os.environ.get("NM")
    if env_nm:
        tools.append(env_nm)
    for name in ("llvm-nm", "nm"):
        path = shutil.which(name)
        if path and path not in tools:
            tools.append(path)
    if not tools:
        raise RuntimeError("no nm scanner available (set NM or install nm)")
    return tools


def _run(tool, extra, archive):
    """Run nm, tolerating a nonzero exit; return stdout text (may be empty)."""
    try:
        proc = subprocess.run([tool, *extra, archive], text=True,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)
    except OSError as exc:
        raise RuntimeError(f"failed to run nm scanner {tool}: {exc}")
    return proc.stdout

def undefined_symbols(archive):
    outputs = []
    # Try the undefined-only form first and a full table as a fallback, so a
    # nm that rejects the -u flag still contributes its full symbol listing.
    for tool in _nm_tools():
        for extra in (("-u",), ()):
            text = _run(tool, extra, archive)
            if text:
                outputs.append(text)
    tokens = set()
    for text in outputs:
        for line in text.splitlines():
            parts = line.split()
            # GNU and Darwin both render undefined entries as "  U name".
            if len(parts) == 2 and parts[0] == "U":
                tokens.add(parts[1])
    if not tokens:
        raise RuntimeError(f"nm produced no readable symbols for {archive}")
    return tokens


def main(archive):
    undef = undefined_symbols(archive)
    hits = set()
    for sym in undef:
        # Strip a single Mach-O underscore so "_malloc" matches "malloc".
        bare = sym[1:] if sym.startswith("_") else sym
        if bare in PLAIN_FORBIDDEN or sym in PLAIN_FORBIDDEN:
            hits.add(sym)
        if sym in ITANIUM_FORBIDDEN:
            hits.add(sym)
        # Rust v0 mangling keeps the module path readable on ELF.
        if "core::panicking" in sym:
            hits.add(sym)
    if hits:
        print(f"FAIL: forbidden undefined symbols in {archive}: "
              f"{', '.join(sorted(hits))}", file=sys.stderr)
        return 1
    print(f"PASS: {archive} exports no panic/allocator/exception symbols")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(f"usage: {sys.argv[0]} <staticlib.a>")
    try:
        sys.exit(main(sys.argv[1]))
    except RuntimeError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
