#!/bin/bash
set -eu
out=$PWD/target/${PROFILE:-release}
src=syscall-server/test/assets
export BPFTIME_MAP_BUILD=$out SHM_HELPER=$out/shm_helper MAP_HELPER=$out/map_helper
export SERVER=$out/libbpftime-syscall-server.so AGENT=$out/libbpftime-agent.so
export DEFAULT_LOGGER_OUTPUT_PATH=${DEFAULT_LOGGER_OUTPUT_PATH:-} VERIFIER=${VERIFIER:-0}
cc "$src/shm_allocation_test_helper.c" -ldl -o "$SHM_HELPER"
cc "$src/map_syscall_test_helper.c" -pthread -o "$MAP_HELPER"
cc -fPIC -Iruntime/include -I"$out/include" -Iattach/base_attach_impl -c "$src/runtime_fixture.c" -o "$out/runtime_fixture.o"
cc -fPIC -Iruntime/include -I"$out/include" -c tools/fuzz/map_ops_fuzzer.c -o "$out/map_ops_fuzzer.o"
ar crs "$out/libbpftime_map_replay.a" "$out/runtime_fixture.o" "$out/map_ops_fuzzer.o"
cargo rustc --locked --offline -p bpftime_runtime --profile test --lib -- \
    -C link-arg=-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc --emit=link="$out/bpftime_runtime_tests"
"$out/bpftime_runtime_tests" "$@"
