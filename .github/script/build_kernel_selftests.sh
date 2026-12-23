#!/usr/bin/env bash
# Shared by the manual publisher and the cold fallback before publication.
set -euo pipefail

sudo apt-get update -y
sudo apt-get install -y --no-install-recommends build-essential python3 libelf-dev \
  zlib1g-dev clang llvm lld libc6-dev-i386 libssl-dev pkg-config rsync \
  bc bison flex dwarves xz-utils curl tar zstd

linux=$(mktemp -d "$RUNNER_TEMP/linux-src.XXXXXXXX")
if ! curl -fSL --retry 5 --retry-delay 5 \
  "https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-6.6.tar.xz" | \
  tar -xJ --strip-components=1 -C "$linux"; then
  rm -rf "$linux" && mkdir -p "$linux"
  curl -fSL --retry 5 --retry-delay 5 \
    "https://github.com/torvalds/linux/archive/refs/tags/v6.6.tar.gz" | \
    tar -xz --strip-components=1 -C "$linux"
fi
ks=tools/testing/selftests/bpf
KS="$linux/$ks"
# v6.6 pyperf180 crashes clang 18's BPF backend ("Branch target out of
# insn range"). Backport the upstream stable fix (torvalds/linux
# 100888fb6d8a, shipped in linux-6.6.y): cap the loop unroll count for
# BPF cpu versions below v4, whose 16-bit branch offsets are the limit.
python3 - "$KS/progs/pyperf180.c" <<'PY'
import pathlib, sys
path = pathlib.Path(sys.argv[1])
text = path.read_text()
if "UNROLL_COUNT" not in text:
    guard = (
        "#ifdef __BPF_CPU_VERSION__\n"
        "#if __BPF_CPU_VERSION__ < 4\n"
        "#define UNROLL_COUNT 90\n"
        "#endif\n"
        "#elif __clang_major__ == 18\n"
        "#define UNROLL_COUNT 90\n"
        "#endif\n\n"
    )
    path.write_text(
        text.replace('#include "pyperf.h"',
                     guard + '#include "pyperf.h"', 1))
PY
KB="$RUNNER_TEMP/linux-build"
mkdir -p "$KS/tools/build/bpftool" "$KS/tools/sbin"
JOBS=$(nproc); [ "$JOBS" -gt 4 ] && JOBS=4
# The v6.6 BPF programs need v6.6 kernel types, not the runner kernel's:
# build a v6.6 vmlinux with the selftests config and use its BTF.
make -C "$linux" O="$KB" defconfig
"$linux/scripts/kconfig/merge_config.sh" -m -O "$KB" \
  "$KB/.config" "$KS/config" "$KS/config.x86_64"
make -C "$linux" O="$KB" olddefconfig
make -C "$linux" O="$KB" vmlinux -j"$JOBS"
make -C "$linux/tools/bpf/bpftool" \
  OUTPUT="$KS/tools/build/bpftool/" bootstrap -j"$JOBS"
ln -sf ../build/bpftool/bootstrap/bpftool "$KS/tools/sbin/bpftool"
touch "$KS/bpf_testmod.ko"
# uprobe_multi.c defines 50k functions; build it serially without -g to avoid cc1 OOM.
# Overriding CFLAGS drops the Makefile's -I$(CURDIR); keep it for the in-tree sdt.h.
make -C "$KS" "$KS/uprobe_multi" CFLAGS="-O0 -Wall -I$KS" -j1
MAKE_ARGS=(-o "$KS/bpf_testmod.ko" -o "$KS/tools/sbin/bpftool"
  CLANG=clang LLC=llc LLVM_STRIP=llvm-strip
  VMLINUX_BTF="$KB/vmlinux" -j"$JOBS")
make -C "$KS" test_progs "${MAKE_ARGS[@]}"
make -C "$KS" test_maps "${MAKE_ARGS[@]}"
make -C "$KS" bench CC="gcc -fpatchable-function-entry=5" "${MAKE_ARGS[@]}"

# Link the per-case map runner while the kernel headers and objects are available.
PYTHONPATH=.github/script python3 - "$KS" <<'PYTHON'
import sys
from run_kernel_selftests import build_map_dispatcher
build_map_dispatcher(sys.argv[1], sys.argv[1] + "/test_maps_dispatch")
PYTHON

# Verifier suites use embedded skeletons. Only these discovery cases open
# external objects. The btf_dump cases are outside TEST_PROGS_MANIFEST.
tar -C "$linux" --zstd -cf "$RUNNER_TEMP/linux-v6.6-selftests-x86_64.tar.zst" \
  "$ks"/{test_progs,bench,uprobe_multi,test_maps_dispatch,map_tests/tests.h} \
  "$ks"/test_{global_data,pinning,pinning_invalid,rdonly_maps,queue_map,stack_map}.bpf.o \
  "$ks"/test_map_in_map{,_invalid}.bpf.o \
  "$ks"/tailcall{1..6}.bpf.o "$ks"/tailcall_bpf2bpf{1..4}.bpf.o
