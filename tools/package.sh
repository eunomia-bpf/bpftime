#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

crates=(
  bpftime_build
  bpftime_vm
  bpftime_runtime
  bpftime_standalone
  bpftime_kernel_user_map
  bpftime-verifier
  bpftime_perf_event
  bpftime_attach_common
  bpftime_trap
  bpftime_frida
  bpftime-nv-attach-impl
  bpftime
)

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export CARGO_TARGET_DIR="$tmp/target"

args=()
for c in "${crates[@]}"; do
  args+=(-p "$c")
done

cargo package --locked --no-verify "${args[@]}"

for archive in "$CARGO_TARGET_DIR"/package/*.crate; do
  tar -xzf "$archive" -C "$tmp"
done

for manifest in "$tmp"/*/Cargo.toml; do
  if grep -F '../' "$manifest"; then
    echo "error: packaged manifest contains parent-directory escape: $manifest" >&2
    exit 1
  fi
done

# Verify leaf crate compiles completely standalone from its unpacked tarball.
(cd "$tmp"/bpftime_build-* && cargo check --offline)
