#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
case ${1:-native} in
    native) set --; path=release ;;
    aarch64) set -- --target aarch64-unknown-linux-gnu; path=$2/release ;;
    *) exit 2 ;;
esac
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
for n in first second; do
    cargo build -p inline-hook --release --frozen --target-dir "$root/$n" "$@"
    (cd "$root/$n/$path" && sha256sum libinline_hook.so libinline_hook.a) >"$root/$n.sha"
done
diff -u "$root/first.sha" "$root/second.sha"
for ext in so a; do
    cmp "$root/first/$path/libinline_hook.$ext" "$root/second/$path/libinline_hook.$ext"
done
cat "$root/first.sha"
