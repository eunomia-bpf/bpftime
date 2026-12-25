#!/bin/sh
set -eu
arch=$1
dir=$2
lib=$dir/libinline_hook
otool -L "$lib.dylib"
test "$(otool -L "$lib.dylib" | awk 'NR>2 {print $1}')" = /usr/lib/libSystem.B.dylib
expected=$(grep -o 'ih_[a-z_]*' bindings/c/exports.map | LC_ALL=C sort)
exports=$(nm -gUj "$lib.dylib" | sed 's/^_//' | LC_ALL=C sort)
printf '%s\n' "$exports"
test "$exports" = "$expected"
# Use the compiler's own bitcode reader for Rust static archives.
host=$(rustc -vV | sed -n 's/^host: //p')
nm="$(rustc --print sysroot)/lib/rustlib/$host/bin/llvm-nm"
symbols=$("$nm" -gmU "$lib.a")
archive=$(printf '%s\n' "$symbols" | awk '/ external _ih_/ && !/private external/ {sub(/^_/, "", $NF); print $NF}' | LC_ALL=C sort)
printf '%s\n' "$archive"
test "$archive" = "$expected"
for ext in dylib a; do
    echo "Testing $arch $ext (C11 core + GOT + live)"
    clang -arch "$arch" -std=c11 -O2 -Wall -Wextra -Werror -Iinclude tests/c/macos_test.c \
        "$lib.$ext" -Wl,-rpath,"$PWD/$dir" -o "$dir/macos_test"
    "$dir/macos_test"
    echo "Testing $arch $ext (C++ exception unwind + longjmp across return probes)"
    clang++ -arch "$arch" -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude tests/c/macos_unwind.cpp \
        "$lib.$ext" -Wl,-rpath,"$PWD/$dir" -Wl,-sectalign,__TEXT,__ihunwind,0x4000 -o "$dir/macos_unwind"
    "$dir/macos_unwind"
done
