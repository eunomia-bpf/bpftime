#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
os=$(uname -s | tr A-Z a-z)
arch=$(uname -m)
case "$arch" in aarch64) arch=arm64;; riscv64) exit 0;; esac
[ "$os" != darwin ] || os=macos
version=17.27.6
mkdir -p third_party/frida
for kind in gum core; do
    kit=frida-$kind-devkit-$version-$os-$arch.tar.xz
    path=third_party/frida/$kit
    if [ ! -s "$path" ]; then
        curl -fLsS --retry 3 "https://github.com/frida/frida/releases/download/$version/$kit" -o "$path.part"
        mv "$path.part" "$path"
    fi
done
