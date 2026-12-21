#!/bin/sh
set -eu
arch=$1
dir=$2
lib=$dir/libinline_hook
otool -L "$lib.dylib"
test "$(otool -L "$lib.dylib" | awk 'NR>2 {print $1}')" = /usr/lib/libSystem.B.dylib
expected=$(grep -o 'ih_[a-z_]*' ffi/exports.map | LC_ALL=C sort)
exports=$(nm -gUj "$lib.dylib" | sed 's/^_//' | LC_ALL=C sort)
printf '%s\n' "$exports"
test "$exports" = "$expected"
# Inspect the library object separately from Rust's bitcode support objects.
member=$(ar -t "$lib.a" | grep '^inline_hook-.*[.]o$')
ar -p "$lib.a" "$member" > "$dir/inline_hook.o"
symbols=$(nm -gmU "$dir/inline_hook.o")
archive=$(printf '%s\n' "$symbols" | awk '/ external _ih_/ && !/private external/ {sub(/^_/, "", $NF); print $NF}' | LC_ALL=C sort)
test "$archive" = "$expected"
for ext in dylib a; do
    echo "Testing $arch $ext"
    clang -arch "$arch" -std=c11 -O2 -Wall -Wextra -Werror -Iinclude tests/macos_test.c \
        "$lib.$ext" -Wl,-rpath,"$PWD/$dir" -o "$dir/macos_test"
    "$dir/macos_test"
done
