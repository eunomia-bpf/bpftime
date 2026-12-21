#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
dir=target/release
if [ "${1:-}" = aarch64 ]; then dir=target/aarch64-unknown-linux-gnu/release; fi
lib=$dir/libinline_hook
loader=ld-linux-x86-64.so.2
if [ "${1:-}" = aarch64 ]; then loader=ld-linux-aarch64.so.1; fi
needed=$(readelf -d "$lib.so" | awk '/NEEDED/ {gsub(/[][]/, "", $NF); print $NF}' | LC_ALL=C sort)
test "$needed" = "$(printf '%s\n' "$loader" libc.so.6)"
nm -D --defined-only "$lib.so"
readelf --dyn-syms --wide "$lib.so"
exports=$(nm -D --defined-only --format=just-symbols "$lib.so" | LC_ALL=C sort)
expected=$(sed -n '/global:/,/local:/p' ffi/exports.map | grep -o 'ih_[a-z_]*' | LC_ALL=C sort)
test "$exports" = "$expected"
# The shared link rejects undefined references. An archive defers resolution
# until the consumer link, so also inspect all members for the panic sentinel.
for file in "$lib.so" "$lib.a"; do
  symbols=$(readelf -Ws "$file")
  if printf '%s\n' "$symbols" | grep -F ih_unreachable_panic; then exit 1; fi
done
