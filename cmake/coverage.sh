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
    perl -MCwd=abs_path -pe 's/^SF:(.*)/"SF:".abs_path($1)/e' > build/rust.info

grep -q '^SF:.*\.rs$' build/rust.info
grep -Eq '^LH:[1-9]' build/rust.info
reports=(-a build/rust.info)
dirs=()
for dir in "$@"; do
    if [ -n "$(find "$dir" -name '*.gcda' -print -quit)" ]; then
        dirs+=(--directory "$dir")
    fi
done
if (( ${#dirs[@]} )); then
    gcc_version=$("${CC:-cc}" -dumpversion)
    gcov=$(command -v "gcov-${gcc_version%%.*}" || command -v gcov)
    # lcov 2 fails on an --exclude pattern that matches nothing; lcov 1 has no
    # `unused` error class and rejects it.
    ignore=()
    lcov --version | grep -q 'version 1\.' || ignore=(--ignore-errors unused)
    lcov --capture "${dirs[@]}" --gcov-tool "$gcov" --exclude '/usr/*' "${ignore[@]}" \
        --output-file build/native.info
    reports+=(-a build/native.info)
fi
lcov "${reports[@]}" -o lcov.info
