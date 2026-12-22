#!/usr/bin/env bash
set -euo pipefail

llvm=$(rustc --print target-libdir)/../bin
# Test and native builds can give the same function different counter layouts.
# Match %b to its linked image before combining line counts.
while IFS= read -r -d '' file; do
    id=$(readelf -n "$file" | awk '/Build ID:/ {print $3}')
    profiles=(build/profraw/"$id"-*.profraw)
    [[ -n "$id" && -f ${profiles[0]} ]] || continue
    readelf -SW "$file" | grep -F " __llvm_covmap " >/dev/null || continue
    "$llvm/llvm-profdata" merge -sparse "${profiles[@]}" -o "build/profraw/$id.profdata"
    "$llvm/llvm-cov" export --format=lcov --instr-profile="build/profraw/$id.profdata" \
        --ignore-filename-regex='(/\.cargo/|/rustc/|/third_party/|/tests/)' "$file"
done < <(find "$@" -type f -executable \( -name 'bpftime*' -o -name 'libbpftime*.so' \) -print0) |
    perl -MCwd=abs_path -pe 's{^SF:(.+)}{"SF:".(abs_path($1) // $1)}e' > build/rust.info

grep -q '^SF:.*\.rs$' build/rust.info
grep -Eq '^LH:[1-9]' build/rust.info
reports=(-a build/rust.info)
dirs=()
for dir in "$@"; do
    if [ -n "$(find "$dir" -name '*.gcda' -print -quit)" ]; then
        dirs+=(--directory "$dir")
    fi
done
capture_ignore=()
merge_ignore=()
if ! lcov --version | grep -q 'version 1\.'; then
    # lcov 2 checks unmatched exclusions and malformed or empty Rust records.
    capture_ignore=(--ignore-errors unused)
    merge_ignore=(--ignore-errors format,empty)
fi
if (( ${#dirs[@]} )); then
    gcc_version=$("${CC:-cc}" -dumpversion)
    gcov=$(command -v "gcov-${gcc_version%%.*}" || command -v gcov)
    lcov --capture "${dirs[@]}" --gcov-tool "$gcov" --exclude '/usr/*' "${capture_ignore[@]}" \
        --output-file build/native.info
    reports+=(-a build/native.info)
fi
lcov "${reports[@]}" "${merge_ignore[@]}" -o lcov.info
