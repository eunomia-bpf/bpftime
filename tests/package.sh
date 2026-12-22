#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export CARGO_TARGET_DIR="$tmp/target"
manifest=$PWD/Cargo.toml
# Use Cargo's temporary registry for the pair, without the checkout patch.
cd "$tmp"
cargo package --locked -p verihook-core -p verihook --manifest-path "$manifest"
for archive in "$CARGO_TARGET_DIR"/package/*.crate; do
    tar -xzf "$archive" -C "$tmp"
done

for manifest in verihook-*/Cargo.toml; do
    if grep -F '../' "$manifest"; then exit 1; fi
done
core=$(cd verihook-core-* && pwd)
(cd "$core" && cargo build --release --locked && cargo test --locked)
cd verihook-[0-9]*
printf '\n[patch.crates-io]\nverihook-core = { path = "%s" }\n' "$core" >> Cargo.toml
cargo build --release --offline
cargo test --frozen
