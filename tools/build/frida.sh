#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
os=$(uname -s | tr A-Z a-z)
arch=$(uname -m)
case "$arch" in aarch64) arch=arm64;; riscv64) exit 0;; esac
[ "$os" != darwin ] || os=macos
mkdir -p third_party/frida
# Keep these versions in sync with tools/build/frida.rs.
for spec in gum:17.27.6 core:16.1.2; do
    kind=${spec%:*} version=${spec#*:}
    [ "$#" -eq 0 ] || case " $* " in *" $kind "*) ;; *) continue ;; esac
    kit=frida-$kind-devkit-$version-$os-$arch.tar.xz
    path=third_party/frida/$kit
    if [ ! -s "$path" ]; then
        curl -fLsS --retry 3 "https://github.com/frida/frida/releases/download/$version/$kit" -o "$path.part"
        mv "$path.part" "$path"
    fi
done
