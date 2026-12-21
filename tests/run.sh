#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
arch=${1:-native}
case "$arch" in
  native) cc=cc; dir=target/release; cargo build --release -p inline-hook ;;
  aarch64)
    cc=aarch64-linux-gnu-gcc
    dir=target/aarch64-unknown-linux-gnu/release
    cargo build --release -p inline-hook --target aarch64-unknown-linux-gnu ;;
  *) exit 2 ;;
esac
"$cc" -std=c11 -Wall -Wextra -Werror -pedantic -x c -fsyntax-only include/inline_hook.h
"$cc" -shared -fPIC -fno-builtin -Wl,-z,now,-z,relro tests/got_dso.c -o target/libgot_fixture.so

run_case() {
  name=$1
  shift
  "$cc" -O2 -Wall -Wextra -Iinclude -fPIE -pie -Wl,-z,now,-z,relro "$@" \
    "-L$dir" "-l:libinline_hook.$link" -Wl,-rpath,"$PWD/$dir" -pthread -ldl -o "target/$name"
  execute "target/$name"
}
execute() {
  if [ "$arch" = aarch64 ]; then
    qemu-aarch64 -R 8G -L /usr/aarch64-linux-gnu "$@"
  else
    "$@"
  fi
}
for link in so a; do
  echo "Testing $arch .$link"
  run_case leave tests/leave.c
  run_case fast tests/fast.c
  run_case integration tests/integration.c tests/fixture.S
  run_case negative_security tests/negative_security.c tests/fixture.S
  run_case got tests/got.c tests/got_call.S
  if [ "$arch" = native ]; then
    run_case hotpatch tests/hotpatch.c tests/hotpatch.S
  fi
done
"$cc" -O2 -Wall -Wextra -Iinclude -fPIE -pie -DLATE_LOAD tests/leave.c -pthread -ldl -o target/late
unset GLIBC_TUNABLES
execute target/late "$dir/libinline_hook.so"
