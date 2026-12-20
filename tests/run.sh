#!/bin/sh
set -eu
arch=${1:-native}
if [ "$arch" = aarch64 ]; then
  export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
  cargo build --release -p inline-hook --target aarch64-unknown-linux-gnu
  dir=target/aarch64-unknown-linux-gnu/release
  aarch64-linux-gnu-gcc -O2 -Wall -Wextra -Iinclude tests/integration.c tests/fixture.S -L"$dir" -linline_hook -Wl,-rpath,"$PWD/$dir" -pthread -o target/integration
  qemu-aarch64 -L /usr/aarch64-linux-gnu target/integration
  aarch64-linux-gnu-gcc -O2 -Wall -Wextra -Wl,-z,now,-z,relro -Iinclude tests/got.c tests/got_call.S -L"$dir" -linline_hook -Wl,-rpath,"$PWD/$dir" -pthread -o target/got
  aarch64-linux-gnu-gcc -shared -fPIC -fno-builtin -Wl,-z,now,-z,relro tests/got_dso.c -o target/libgot_fixture.so
  qemu-aarch64 -L /usr/aarch64-linux-gnu target/got
else
  cargo build --release -p inline-hook
  cc -O2 -Wall -Wextra -Iinclude tests/integration.c tests/fixture.S -Ltarget/release -linline_hook -Wl,-rpath,"$PWD/target/release" -pthread -o target/integration
  target/integration
  cc -O2 -Wall -Wextra -Wl,-z,now,-z,relro -Iinclude tests/got.c tests/got_call.S -Ltarget/release -linline_hook -Wl,-rpath,"$PWD/target/release" -pthread -o target/got
  cc -shared -fPIC -fno-builtin -Wl,-z,now,-z,relro tests/got_dso.c -o target/libgot_fixture.so
  target/got
  cc -O2 -Wall -Wextra -Iinclude tests/hotpatch.c tests/hotpatch.S -Ltarget/release -linline_hook -Wl,-rpath,"$PWD/target/release" -pthread -o target/hotpatch
  target/hotpatch
fi
