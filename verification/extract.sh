#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
(ulimit -v 3900000; cargo hax extract --locked inline-hook-core)
# Normalize source paths relative to the repository.
sed -i -e 's/[[:blank:]]*$//' -e 's|\.cargo/lean/../../src/|src/|g' \
    verification/InlineHookCore/Extraction/Funs.lean verification/InlineHookCore/Extraction/Types.lean
python3 verification/flow.py
