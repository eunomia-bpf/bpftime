#!/usr/bin/env python3
"""Link-time gate: libbpftime_runtime_rs.a must never pull in panics, the
allocator, C++ exceptions, unwinding or abort. Run as:
    check_symbols.py <path-to-libbpftime_runtime_rs.a>
Exits non-zero and prints the offending undefined symbols on failure.

Libc names are matched exactly (compiler-rt archives carry internal symbols
such as __compilerrt_abort_impl that are dead at link time); mangled C++ and
Rust panic markers are matched as substrings.

This must work with both GNU nm (Linux) and BSD nm (macOS). BSD nm exits with
status 1 and emits "no symbols"/object-attribute diagnostics on stderr even
when it parsed the archive successfully, so the nm return code is ignored and
the symbol scan on stdout, together with a witness-symbol sanity check, is
the real gate. On Darwin the C ABI carries a single leading underscore, which
is stripped before the exact-name comparison."""
import subprocess
import sys

EXACT_FORBIDDEN = {"malloc", "calloc", "realloc", "free", "abort"}
SUBSTR_FORBIDDEN = (
    "__bpftime_nostd_panic_forbidden",
    "rust_begin_unwind",
    "panic_bounds_check",
    "panic_fmt",
    "_Znwm",
    "_Znam",
    "_ZdlPv",
    "__cxa_throw",
    "__cxa_atexit",
    "_Unwind_Resume",
    "core::panicking",
)
# Defined export that proves nm actually read this crate's objects, so a tool
# that produced no usable output cannot make the gate pass vacuously.
WITNESS_SYMBOL = "bpftime_rs_splitmix64"


def run_nm(library, *flags):
    # Never check=True: BSD nm returns non-zero on benign "no symbols" cases.
    return subprocess.run(
        ["nm", *flags, library], capture_output=True, text=True
    )


def parse_undefined(text):
    # GNU `nm -u` emits "                 U name" (a type column plus the
    # name); BSD/macOS `nm -u` emits the bare name ("_name") since the -u
    # filter already implies undefined. Taking the last whitespace token
    # handles both. Archive member headers always end in ":" and blank lines
    # carry no token, so both are skipped.
    symbols = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.endswith(":"):
            continue
        symbols.add(stripped.split()[-1])
    return symbols


if len(sys.argv) != 2:
    sys.exit("usage: check_symbols.py <static-library>")

library = sys.argv[1]
undefined_roc = run_nm(library, "-u")
full_listing = run_nm(library)

# Sanity check: the archive must contain one of our own defined exports,
# otherwise nm could not read it and any "pass" would be meaningless.
if WITNESS_SYMBOL not in full_listing.stdout:
    sys.exit(
        "gate failure: {} could not be inspected by nm (no defined {} "
        "symbol found); nm stderr was:\n{}".format(
            library, WITNESS_SYMBOL, full_listing.stderr.strip()
        )
    )

undefined = parse_undefined(undefined_roc.stdout)
bad = set()
for token in undefined:
    # macOS prefixes C symbols with one underscore; compare both forms.
    bare = token[1:] if token.startswith("_") else token
    if bare in EXACT_FORBIDDEN or any(
        marker in token for marker in SUBSTR_FORBIDDEN
    ):
        bad.add(token)

if bad:
    print("forbidden undefined symbols in {}:".format(library))
    print("\n".join("  " + s for s in sorted(bad)))
    sys.exit(1)
print("PASS: {} has zero panic/alloc/exception/unwind symbols".format(library))
