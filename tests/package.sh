#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export CARGO_TARGET_DIR="$tmp/target"
manifest=$PWD/Cargo.toml
cd "$tmp"
cargo package --locked -p verihook --manifest-path "$manifest"
for archive in "$CARGO_TARGET_DIR"/package/*.crate; do
    tar -xzf "$archive" -C "$tmp"
done

for manifest in verihook-*/Cargo.toml; do
    if grep -F '../' "$manifest"; then exit 1; fi
done
cd verihook-[0-9]*
cargo build --release --offline
cargo test --frozen
