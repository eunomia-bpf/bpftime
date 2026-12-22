#!/usr/bin/env bash
set -euo pipefail

case "$(uname -m)" in
    riscv64) ;;
    *)
        echo "riscv64 host required; refusing qemu-user or cross-architecture evidence" >&2
        exit 2
        ;;
esac

if [[ -n "$(git status --porcelain --untracked-files=no --ignore-submodules=none)" ]]; then
    echo "clean tracked worktree and submodules required for reproducible evidence" >&2
    exit 3
fi

build_dir="${1:-build-native-riscv64-trap}"
build_type="${BUILD_TYPE:-Release}"

echo "commit=$(git rev-parse HEAD)"
echo "kernel=$(uname -srvm)"
if command -v lscpu >/dev/null 2>&1; then
    lscpu
elif [[ -r /proc/cpuinfo ]]; then
    cat /proc/cpuinfo
else
    echo "CPU topology unavailable"
fi
echo "hardware provenance must be supplied separately by the operator"

flags=(--target-dir "$build_dir" --locked --offline)
if [[ "$build_type" == Release ]]; then flags+=(--release); fi
cargo test "${flags[@]}" -p bpftime_trap
