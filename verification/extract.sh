#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
ulimit -v 3900000
cargo hax extract --locked inline-hook-core
# Normalize line endings from the pretty printer before comparing the snapshot.
sed -i 's/[[:blank:]]*$//' verification/InlineHookCore/Extraction/Funs.lean
