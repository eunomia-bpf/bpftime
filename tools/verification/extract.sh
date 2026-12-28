#!/usr/bin/env bash
set -euo pipefail
unset CI
cd "$(dirname "$0")"
case ${1:-} in
    ""|--write) ;;
    *) echo "Usage: $0 [--write]" >&2; exit 2 ;;
esac
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}"
base=$XDG_CACHE_HOME/hax/tools
aeneas=$base/aeneas/build-cfd79c8
charon=$base/charon/nightly-2026.12.03/charon
rm -rf .lake/generated .lake/values_out
mkdir -p .lake/generated/Extraction
flags=()
while IFS= read -r item || [[ -n $item ]]; do flags+=("--start-from=$item"); done <roots.txt
cargo_args=(--locked --offline -p bpftime_runtime --lib)
"$aeneas/charon" cargo --preset aeneas --no-dedup-serialized-ast --sysroot default "${flags[@]}" \
    --opaque crate::shm::lock::bpftime_shm_lock_try_acquire --opaque crate::shm::lock::skipped \
    --dest-file "$PWD/.lake/bpftime_runtime.llbc" -- "${cargo_args[@]}"
python3 values.py --prepare
"$aeneas/aeneas" -backend lean -no-progress-bar -split-files -sequential \
    -dest .lake/values_out .lake/bpftime_runtime.llbc
python3 values.py .lake/generated/Extraction
"$charon" cargo --ullbc --sysroot default --dest-file "$PWD/.lake/runtime.ullbc" -- "${cargo_args[@]}"
python3 flow.py "$charon" .lake/generated/Runtime.lean
if [[ ${1:-} == --write ]]; then
    mkdir -p BpftimeRuntime/Extraction
    cp .lake/generated/Extraction/*.lean BpftimeRuntime/Extraction/
    cp .lake/generated/Runtime.lean BpftimeRuntime/
fi
diff -ru BpftimeRuntime/Extraction .lake/generated/Extraction
diff -u BpftimeRuntime/Runtime.lean .lake/generated/Runtime.lean
