# Drop -lncurses added by top-level LLVM JIT flags so -static links on Fedora.
string(REPLACE "-lncurses" "" CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS}")
add_executable(bpftime-static-loader-client EXCLUDE_FROM_ALL ../test_static_loader_client.c)
target_compile_options(bpftime-static-loader-client PRIVATE -ffreestanding -fno-stack-protector -fno-pie)
target_link_options(bpftime-static-loader-client PRIVATE -nostdlib -static -no-pie -Wl,--entry=_start)
