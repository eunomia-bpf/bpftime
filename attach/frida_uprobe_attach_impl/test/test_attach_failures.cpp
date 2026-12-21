#include <ebpf-vm.h>
/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_internal.h"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "bpf_attach_ctx.hpp"
#include "ebpf_inst.h"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "common_def.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "bpftime_logger.hpp"
#include <catch2/catch_test_macros.hpp>
#include <string_view>

using namespace bpftime;

// A handler that cannot be instantiated (here: a uprobe whose attach type
// has no registered implementation) used to be reported by one DEBUG line
// per handler while init_attach_ctx_from_handlers still returned 0, so a
// probe that never got attached looked like a successful session. The scan
// now returns the distinct failed handler count through an optional output
// argument and warns once, with the ids, only when the scan is stable.
TEST_CASE("Failed handler instantiation is reported, not swallowed")
{
	test_global_shm session("bpftime-attach-logs");
	test_global_shm fixture("bpftime_attach_failures");
	const ebpf_inst code[] = {
		{ .code = 0xb7, .dst_reg = 0, .src_reg = 0, .off = 0, .imm = 0 },
		{ .code = 0x95, .dst_reg = 0, .src_reg = 0, .off = 0, .imm = 0 },
	};
	REQUIRE(bpftime_progs_create(0,code,2,"prog",0)==0);
	// A uprobe perf event with no attach implementation registered on the
	// context: instantiation fails with -ENOENT.
	REQUIRE(bpftime_uprobe_create(1,-1,"",0,false,0)==1);
    bpftime_perf_event_enable(1);
    bpf_link_create_args args{.prog_fd=0,.target_fd=1};
    REQUIRE(bpftime_link_create(2,&args)==2);
    runtime_config config;
	// bpftime_prog_load reads the VM name from the global runtime config,
	// not from the config argument, so both have to name the VM.
	config.set_vm_name(DEFAULT_VM_NAME);
	runtime_config global_config;
	global_config.set_vm_name(DEFAULT_VM_NAME);
	bpftime::bpftime_set_runtime_config(
		std::move(global_config));

	constexpr std::string_view aggregate_warning =
		"bpftime: 2 handler(s) could not be instantiated: 1 (-2), 2 (-2)";
	auto count_aggregate_warnings = [&]() {
		LogRecord records[64];
		auto n = bpftime_shm_log_ring_drain(records, std::size(records));
		size_t count = 0;
		for (size_t i = 0; i < n; ++i) {
			const auto &r = records[i];
			std::string_view text(
				reinterpret_cast<const char *>(r.data), r.len);
			if (r.level == spdlog::level::warn &&
			    text == aggregate_warning)
				++count;
		}
		return count;
	};

	std::unique_ptr<bpftime_attach_ctx,decltype(&bpftime_ctx_destroy)> ctx(bpftime_attach_ctx_create(),bpftime_ctx_destroy);
	// 1) The optional output argument receives the distinct failed
	// handler count, the good handler stays instantiated, and one
	// aggregate warning carries both ids and their error codes.
	int failed = -1;
	REQUIRE(bpftime_attach_ctx_init_from_handlers(ctx.get(),&failed) == 0);
	REQUIRE(failed == 2);
	REQUIRE(bpftime_program(ctx.get(),0) != nullptr);
	REQUIRE(count_aggregate_warnings() == 1);

	// 2) After the failing handlers are removed and the context is
	// reset, a fresh scan reports zero failures and emits no new
	// aggregate warning.
	bpftime_close(1);
	bpftime_close(2);
	bpftime_ctx_run(ctx.get(),5,-1);
	failed = -1;
	REQUIRE(bpftime_attach_ctx_init_from_handlers(ctx.get(),&failed) == 0);
	REQUIRE(failed == 0);
	REQUIRE(count_aggregate_warnings() == 0);

	// 3) The default nullptr output argument keeps the call working.
	REQUIRE(bpftime_attach_ctx_init_from_handlers(ctx.get(),nullptr) == 0);
	REQUIRE(count_aggregate_warnings() == 0);

	bpftime_attach_ctx_detach_all(ctx.get());
	bpftime_ctx_run(ctx.get(),5,-1);
	bpftime_close(0);
}

// A program whose load fails (here: it calls a helper that was never
// registered) must not stay in the instantiated program table, so
// find_instantiated_prog() never hands out an unloaded program.
TEST_CASE("Failed program load leaves no instantiated program")
{
	test_global_shm fixture("bpftime_attach_failed_load");
	const ebpf_inst code[] = {
		{ .code = 0x85, .dst_reg = 0, .src_reg = 0, .off = 0, .imm = 99999 },
		{ .code = 0x95, .dst_reg = 0, .src_reg = 0, .off = 0, .imm = 0 },
	};
	REQUIRE(bpftime_progs_create(0,code,2,"bad",0)==0);

	runtime_config config;
	config.set_vm_name(DEFAULT_VM_NAME);
	runtime_config global_config;
	global_config.set_vm_name(DEFAULT_VM_NAME);
	bpftime::bpftime_set_runtime_config(
		std::move(global_config));

	std::unique_ptr<bpftime_attach_ctx,decltype(&bpftime_ctx_destroy)> ctx(bpftime_attach_ctx_create(),bpftime_ctx_destroy);
	int failed = -1;
	REQUIRE(bpftime_attach_ctx_init_from_handlers(ctx.get(),&failed) == 0);
	REQUIRE(failed == 1);
	REQUIRE(bpftime_program(ctx.get(),0) == nullptr);

	bpftime_ctx_run(ctx.get(),5,-1);
	bpftime_close(0);
}
