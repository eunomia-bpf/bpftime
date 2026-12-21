#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p benchmarks/vendor benchmarks/out
kit=frida-gum-devkit-17.27.6-linux-x86_64.tar.xz
if [ ! -f "benchmarks/vendor/$kit" ]; then
  gh release download 17.27.6 -R frida/frida -p "$kit" -D benchmarks/vendor
fi
echo "bc03338a2cd34fb33422174a0de1166ab6a108417c0815a7cee20fcf5b332722  benchmarks/vendor/$kit" | sha256sum -c -
if [ ! -f benchmarks/vendor/libfrida-gum.a ]; then
  tar -xJf "benchmarks/vendor/$kit" -C benchmarks/vendor
fi
cargo build --release -p inline-hook
cc -O2 -Wall -Wextra -Iinclude benchmarks/compare.c -Ltarget/release -linline_hook -Wl,-rpath,"$PWD/target/release" -o benchmarks/out/inline
cc -O2 -Wall -Wextra -DUSE_GUM -Ibenchmarks/vendor benchmarks/compare.c -Lbenchmarks/vendor -lfrida-gum -lm -lresolv -latomic -ldl -lrt -pthread -o benchmarks/out/gum
# Link the same measurement code as a shared object to measure retained Gum code.
cc -shared -fPIC -O2 -s -DUSE_GUM -Ibenchmarks/vendor benchmarks/compare.c -Lbenchmarks/vendor -lfrida-gum -lm -lresolv -latomic -ldl -lrt -pthread -o benchmarks/out/libgum-measured.so
stat -c '%n %s bytes' target/release/libinline_hook.so benchmarks/vendor/libfrida-gum.a benchmarks/out/libgum-measured.so
for mode in 0 1 2; do
  for flags in 0 8 16; do
    IH_MODE=$flags taskset -c 0 benchmarks/out/inline "$mode"
    IH_MODE=$flags taskset -c 0 benchmarks/out/inline "$mode" got
  done
  taskset -c 0 benchmarks/out/gum "$mode"
done
taskset -c 0 benchmarks/out/inline 2 direct
