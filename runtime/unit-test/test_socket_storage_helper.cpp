/* SPDX-License-Identifier: MIT */
#include "bpftime_helper_group.hpp"
#include "bpftime_prog.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cstdint>

#if defined(__linux__)
TEST_CASE("Socket storage helper accepts a null socket", "[sk-storage-helper]")
{
    {
#if BPFTIME_LLVM_JIT
        const char *vm = "llvm";
#else
        const char *vm = "ubpf";
#endif
        INFO("VM: " << vm);
        bpftime::runtime_config config;
        config.set_vm_name(vm);
        ebpf_inst instructions[] = {
            {.code=0xb7,.dst_reg=1,.src_reg=0,.off=0,.imm=0},
            {.code=0xb7,.dst_reg=2,.src_reg=0,.off=0,.imm=0},
            {.code=0xb7,.dst_reg=3,.src_reg=0,.off=0,.imm=0},
            {.code=0xb7,.dst_reg=4,.src_reg=0,.off=0,.imm=1},
            {.code=0x85,.dst_reg=0,.src_reg=0,.off=0,.imm=107},
            {.code=0x95,.dst_reg=0,.src_reg=0,.off=0,.imm=0},
        };
        bpftime::bpftime_prog program(instructions, 6, "socket_storage_null", config);
        REQUIRE(bpftime::bpftime_helper_group::get_kernel_utils_helper_group()
                    .add_helper_group_to_prog(&program) == 0);
        REQUIRE(program.bpftime_prog_load(true) == 0);
        uint64_t result = 1, context = 0;
        REQUIRE(program.bpftime_prog_exec(&context, sizeof(context), &result) == 0);
        REQUIRE(result == 0);
    }
}
#endif
