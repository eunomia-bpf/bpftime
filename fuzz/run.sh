#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
dir=target/fuzz
mkdir -p "$dir"
flags=
if [ "${1:-}" = libfuzzer ]; then
    flags="-Cpasses=sancov-module -Cllvm-args=-sanitizer-coverage-level=3 -Cllvm-args=-sanitizer-coverage-inline-8bit-counters -Cllvm-args=-sanitizer-coverage-pc-table"
fi
rustc -Dwarnings --edition=2021 $flags --crate-name inline_hook_core --crate-type rlib src/engine/mod.rs -o "$dir/libcore_fuzz.rlib"
set -- -Dwarnings --edition=2021 $flags --extern inline_hook_core="$dir/libcore_fuzz.rlib" fuzz/input.rs
if [ -n "$flags" ]; then
    rustc "$@" --cfg fuzzer --crate-type staticlib -Cpanic=abort -o "$dir/input.a"
    "${CLANG:-clang}" -fsanitize=fuzzer "$dir/input.a" -lpthread -ldl -lm -o "$dir/fuzz"
else
    rustc "$@" -o "$dir/smoke"
    "$dir/smoke"
fi
