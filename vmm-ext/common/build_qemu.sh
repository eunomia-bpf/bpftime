#!/usr/bin/env bash
# 編譯專題用的 QEMU。A、B 和實體機都用這支腳本，確保版本完全一致。
# 用法：./vmm-ext/common/build_qemu.sh
#   QEMU_SRC=路徑   原始碼位置（預設 ~/src/qemu）
#   JOBS=N          平行編譯數（預設 nproc）
set -euo pipefail

QEMU_TAG="v11.1.4"
QEMU_COMMIT="d82d183997549b1c62836a19621dad1cb48fbaf5"
QEMU_REPO="https://gitlab.com/qemu-project/qemu.git"
QEMU_SRC="${QEMU_SRC:-$HOME/src/qemu}"
JOBS="${JOBS:-$(nproc)}"

# 檢查必要套件（缺 slirp 的話 -netdev user 會不能用）
for pc in glib-2.0 pixman-1 slirp; do
  pkg-config --exists "$pc" || { echo "缺少 $pc，請先 apt install 對應的 -dev 套件" >&2; exit 1; }
done
command -v dtrace >/dev/null || { echo "缺少 dtrace，請 apt install systemtap-sdt-dev" >&2; exit 1; }

# 取得指定版本的原始碼
if [ ! -d "$QEMU_SRC/.git" ]; then
  git clone --depth 1 --branch "$QEMU_TAG" "$QEMU_REPO" "$QEMU_SRC"
else
  git -C "$QEMU_SRC" fetch --depth 1 origin tag "$QEMU_TAG"
  git -C "$QEMU_SRC" checkout -q "$QEMU_TAG"
fi
actual=$(git -C "$QEMU_SRC" rev-parse HEAD)
if [ "$actual" != "$QEMU_COMMIT" ]; then
  echo "錯誤：$QEMU_TAG 的 commit 是 $actual，預期是 $QEMU_COMMIT" >&2
  exit 1
fi

# configure（已經 configure 過就跳過；要重來就把 build 目錄刪掉）
mkdir -p "$QEMU_SRC/build"
cd "$QEMU_SRC/build"
if [ ! -f build.ninja ]; then
  ../configure --target-list=x86_64-softmmu --enable-kvm --enable-slirp \
    --enable-trace-backends=simple,dtrace \
    --extra-cflags="-g -fno-omit-frame-pointer" \
    --disable-werror --disable-docs
fi
ninja -j"$JOBS"

./qemu-system-x86_64 --version
echo "完成：$QEMU_SRC/build/qemu-system-x86_64（$QEMU_TAG，$QEMU_COMMIT）"
