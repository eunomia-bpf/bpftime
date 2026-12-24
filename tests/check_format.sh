#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

configs=$(find . -name .git -prune -o \( -name rustfmt.toml -o -name .rustfmt.toml \) -print)
if [ -n "$configs" ]; then
    printf 'Remove rustfmt overrides:\n%s\n' "$configs" >&2
    exit 1
fi
if grep -rn 'rustfmt::skip' src/ bindings/ fuzz/; then
    exit 1
else
    test "$?" -eq 1
fi
# Check all tracked Rust sources, including tests outside Cargo targets.
if git grep -nE 'rustfmt[[:space:]]*::[[:space:]]*skip' -- '*.rs'; then
    exit 1
else
    test "$?" -eq 1
fi
