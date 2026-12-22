#!/bin/sh
set -eu
version=$1
target=$2
case "$target" in
    *-apple-darwin) ext=dylib ;;
    *-unknown-linux-gnu) ext=so ;;
    *) exit 1 ;;
esac
cargo build --locked --release -p inline-hook --target "$target"
sdk="dist/verihook-v$version-$target"
mkdir -p "$sdk/lib/pkgconfig" "$sdk/include" "$sdk/examples"
cp README.md LICENSE "$sdk/"
cp include/inline_hook.h "$sdk/include/"
cp examples/smoke.c "$sdk/examples/"
lib="target/$target/release/libinline_hook"
cp "$lib.$ext" "$lib.a" "$sdk/lib/"
if [ "$ext" = dylib ]; then
    install_name_tool -id @rpath/libinline_hook.dylib "$sdk/lib/libinline_hook.dylib"
    codesign --force --sign - "$sdk/lib/libinline_hook.dylib"
fi
sed -e 's|@pc_prefix@|../..|g' -e 's|@CMAKE_INSTALL_LIBDIR@|lib|g' \
    -e 's|@CMAKE_INSTALL_INCLUDEDIR@|include|g' -e "s|@PROJECT_VERSION@|$version|g" \
    -e 's/^Name:.*/Name: verihook/' inline_hook.pc.in > "$sdk/lib/pkgconfig/verihook.pc"
tar -czf "$sdk.tar.gz" -C dist "$(basename "$sdk")"
