/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpf_attach_ctx.hpp"
#include "bpftime_ufunc.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "uprobe_attach_private_data.hpp"
#include "frida_uprobe_attach_impl.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "bpftime_config.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "spdlog/spdlog.h"
#include <cstdlib>
#include "bpftime_object.hpp"
#include <cassert>
#include <cstdint>
#include <iostream>
#include <ostream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <bpftime_prog.hpp>
#include <catch2/catch_test_macros.hpp>
#include <unit-test/common_def.hpp>
using namespace bpftime;
using namespace bpftime::attach;


// This is the original function to hook.
// optnone attribute may be needed to prevent LTO from optimizing the function
extern "C" __attribute__((__noinline__, noinline)) int
_bpftime_test_shm_progs_attach_my_function(int parm1, const char *str, char c)
{
	asm("");
	SPDLOG_INFO("origin func: Args: {}, {}, {}", parm1, str, c);
	volatile int ret = 35;
	return ret;
}

extern "C" __attribute__((__noinline__, noinline)) int
_bpftime_test_shm_progs_attach_my_uprobe_function(int parm1, const char *str,
						  char c)
{
	asm("");
	SPDLOG_INFO("my_uprobe_function: Args: {}, {}, {}", parm1,
		    (const char *)str, c);
	volatile int ret = 35;
	return ret;
}

extern "C" int add_func(int a, int b)
{
	int res = a + b;
	printf("helper-add %d = %d + %d\n", res, a, b);
	return res;
}

extern "C" uint64_t print_func(char *str)
{
	SPDLOG_INFO("Print func: {:x}", (uintptr_t)str);
	printf("helper-print: %s\n", str);
	return 0;
}

static const char *obj_path = TOSTRING(EBPF_PROGRAM_PATH_REPLACE);

static void register_ufunc_for_print_and_add()
{
	ebpf_ufunc_func_info func2 = { "add_func",
				       UFUNC_FN(add_func),
				       UFUNC_TYPE_INT32,
				       { UFUNC_TYPE_INT32, UFUNC_TYPE_INT32 },
				       2,
				       0,
				       false };
	bpftime_ufunc_resolve_from_info(func2,
					&attach::find_function_addr_by_name);

	ebpf_ufunc_func_info func1 = { "print_func",
				       UFUNC_FN(print_func),
				       UFUNC_TYPE_INT64,
				       { UFUNC_TYPE_POINTER },
				       1,
				       0,
				       false };
	bpftime_ufunc_resolve_from_info(func1,
					&attach::find_function_addr_by_name);
}

static int attach_uprobe()
{
	std::uint64_t offset = 0;
	void *module_base_self = attach::get_module_base_addr("");
	void *my_uprobe_function_addr = attach::find_function_addr_by_name(
		"_bpftime_test_shm_progs_attach_my_uprobe_function");
	offset = (uintptr_t)my_uprobe_function_addr -
		 (uintptr_t)module_base_self;
	SPDLOG_INFO("my_uprobe_function_addr: {:x}, offset: {}",
		    (uintptr_t)my_uprobe_function_addr, offset);
	// attach uprobe
	REQUIRE(bpftime_uprobe_create(4,-1,"",offset,false,0)==4);
    bpftime_perf_event_enable(4);
    bpf_link_create_args args{.prog_fd=0,.target_fd=4};
    return bpftime_link_create(6,&args);
}
static int attach_replace(bpftime_prog *prog){
    void *module_base_self = attach::get_module_base_addr("");
	void *my_function_addr =
		(void *)_bpftime_test_shm_progs_attach_my_function;
	std::uint64_t offset =
		(uintptr_t)my_function_addr - (uintptr_t)module_base_self;
	REQUIRE(bpftime_progs_create(0,prog->get_insns().data(),prog->get_insns().size(),prog->prog_name(),0)==0);
    REQUIRE(bpftime_add_ureplace_or_override(3,-1,"",offset,true)==3);
    bpf_link_create_args args{.prog_fd=0,.target_fd=3};
    return bpftime_link_create(5,&args);
}

static void handle_sub_process(const char *name)
{
	int res = 0;
	SPDLOG_INFO("Subprocess started, pid = {}", getpid());
	// test for no attach
	res = _bpftime_test_shm_progs_attach_my_function(1, "hello aaa", 'c');
	SPDLOG_INFO("origin func return: {}", res);
	assert(res == 35);
	bpftime_destroy_global_shm();bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
	// init the attach ctx
	std::unique_ptr<bpftime_attach_ctx,decltype(&bpftime_ctx_destroy)> ctx(bpftime_attach_ctx_create(),bpftime_ctx_destroy);
	REQUIRE((attach::backend<attach::frida_attach_impl,uprobe_attach_private_data, ATTACH_UPROBE, ATTACH_URETPROBE, ATTACH_UPROBE_OVERRIDE,
		  ATTACH_UREPLACE >(ctx.get())!=nullptr));
	register_ufunc_for_print_and_add();
	runtime_config config;
	bpftime_config()->enable_ufunc_helper_group=true;
	REQUIRE(bpftime_attach_ctx_init_from_handlers(ctx.get(),nullptr) == 0);

	// test for attach
	res = _bpftime_test_shm_progs_attach_my_function(1, "hello replace",
							 'c');
	SPDLOG_INFO("Hooked func return: {}", res);

	assert(res == 100);
	_bpftime_test_shm_progs_attach_my_uprobe_function(2, "hello uprobe",
							  'd');

	ctx.reset();bpftime_close(0);
	SPDLOG_INFO("Subprocess exited");
	_exit(0);
}

__attribute__((optnone)) TEST_CASE("Test shm progs attach")
{
	bpftime::runtime_config config;
	spdlog::set_level(spdlog::level::debug);
	SPDLOG_INFO("parent process start");
	test_shm_name name("my_shm_attach_test");
	test_global_shm fixture(name);
	// open the object file
	bpftime_object *obj = bpftime_object_open(obj_path, std::move(config));
	REQUIRE(obj != nullptr);
	bpftime_prog *prog = bpftime_object__next_program(obj, NULL);
	REQUIRE(prog != nullptr);
	// init the attach ctx
	std::unique_ptr<bpftime_attach_ctx,decltype(&bpftime_ctx_destroy)> ctx(bpftime_attach_ctx_create(),bpftime_ctx_destroy);
	REQUIRE((attach::backend<attach::frida_attach_impl,uprobe_attach_private_data, ATTACH_UPROBE, ATTACH_URETPROBE, ATTACH_UPROBE_OVERRIDE,
		  ATTACH_UREPLACE >(ctx.get())!=nullptr));
	register_ufunc_for_print_and_add();
	int replace_link_id = attach_replace(prog);
	int uprobe_link_id = attach_uprobe();

	bpftime_config()->enable_ufunc_helper_group=true;
	bpftime_attach_ctx_init_from_handlers(ctx.get(),nullptr);

	// test for attach replace
	int res = 0;
	res = _bpftime_test_shm_progs_attach_my_function(1, "hello replace",
							 'c');
	// We have to use volatile. If not, LTO will optimize the process to
	// pass arguments..
	volatile int arg1 = 2;
	const char *arg2 = "hello uprobe";
	volatile char arg3 = 'd';
	res = _bpftime_test_shm_progs_attach_my_uprobe_function(arg1, arg2,
								arg3);
	SPDLOG_INFO("Hooked func return: {}", res);
	REQUIRE(bpftime_ctx_run(ctx.get(),3,replace_link_id) == 0);
	REQUIRE(bpftime_ctx_run(ctx.get(),3,uprobe_link_id) == 0);

	int pid = fork();
	if (pid == 0) {
		handle_sub_process(name);
	} else {
		int status;
		int ret = waitpid(pid, &status, 0);
		REQUIRE(ret != -1);
		REQUIRE(WIFEXITED(status));
		REQUIRE(WEXITSTATUS(status) == 0);
		SPDLOG_INFO("Subprocess exited, from server");
		REQUIRE(!bpftime_is_prog_fd(0));
		SPDLOG_INFO("Server exiting..");
		bpftime_object_close(obj);
	}
}
