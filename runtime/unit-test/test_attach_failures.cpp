/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_internal.h"
#include <bpftime_shm_internal.hpp>
#include "bpf_attach_ctx.hpp"
#include "ebpf_inst.h"
#include "handler/handler_manager.hpp"
#include "handler/link_handler.hpp"
#include "common_def.hpp"
#include "handler/perf_event_handler.hpp"
#include "handler/prog_handler.hpp"
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <string>
#include <unistd.h>

using namespace bpftime;
using namespace boost::interprocess;

namespace {
// Restores the process-wide default logger even when a REQUIRE aborts the
// test with an exception, so later tests never log through a dead sink.
struct logger_restore_guard {
	std::shared_ptr<spdlog::logger> previous;
	explicit logger_restore_guard(
		std::shared_ptr<spdlog::logger> logger)
		: previous(std::move(logger))
	{
	}
	~logger_restore_guard()
	{
		spdlog::set_default_logger(previous);
	}
};
} // namespace

// A handler that cannot be instantiated (here: a uprobe whose attach type
// has no registered implementation) used to be reported by one DEBUG line
// per handler while init_attach_ctx_from_handlers still returned 0, so a
// probe that never got attached looked like a successful session. The scan
// now returns the distinct failed handler count through an optional output
// argument and warns once, with the ids, only when the scan is stable.
TEST_CASE("Failed handler instantiation is reported, not swallowed")
{
	const std::string name =
		"bpftime_attach_failures_" + std::to_string(getpid());
	::shm_remove remover{ std::string(name) };
	managed_shared_memory segment(create_only, name.c_str(), 1 << 20);
	REQUIRE(segment.get_segment_manager() != nullptr);
	auto *manager = segment.construct<handler_manager>("manager")(segment, 8);
	REQUIRE(manager != nullptr);

	const ebpf_inst code[] = {
		{ .code = 0xb7, .dst_reg = 0, .src_reg = 0, .off = 0, .imm = 0 },
		{ .code = 0x95, .dst_reg = 0, .src_reg = 0, .off = 0, .imm = 0 },
	};
	REQUIRE(manager->set_handler(0,
				     bpf_prog_handler(segment, code, 2, "prog", 0),
				     segment) == 0);
	// A uprobe perf event with no attach implementation registered on the
	// context: instantiation fails with -ENOENT.
	bpf_perf_event_handler event(false, 0, -1, "", 0, segment);
	event.enable();
	REQUIRE(manager->set_handler(1, std::move(event), segment) == 1);
	REQUIRE(manager->set_handler(2, bpf_link_handler(0, 1), segment) == 2);

	runtime_config config;
	// bpftime_prog_load reads the VM name from the global runtime config,
	// not from the config argument, so both have to name the VM.
	config.set_vm_name(DEFAULT_VM_NAME);
	runtime_config global_config;
	global_config.set_vm_name(DEFAULT_VM_NAME);
	bpftime::shm_holder.global_shared_memory.set_runtime_config(
		std::move(global_config));

	std::ostringstream logs;
	auto previous_logger = spdlog::default_logger();
	auto logger = std::make_shared<spdlog::logger>(
		"attach_failures",
		std::make_shared<spdlog::sinks::ostream_sink_mt>(logs));
	logger->set_level(spdlog::level::warn);
	logger->set_pattern("%v");
	spdlog::set_default_logger(logger);
	logger_restore_guard restore_logger(previous_logger);

	const std::string aggregate_warning =
		"bpftime: 2 handler(s) could not be instantiated: 1 (-2), 2 (-2)";
	auto count_aggregate_warnings = [&]() {
		const std::string text = logs.str();
		size_t count = 0;
		size_t pos = 0;
		while ((pos = text.find(aggregate_warning, pos)) !=
		       std::string::npos) {
			++count;
			pos += aggregate_warning.size();
		}
		return count;
	};

	bpf_attach_ctx ctx;
	// 1) The optional output argument receives the distinct failed
	// handler count, the good handler stays instantiated, and one
	// aggregate warning carries both ids and their error codes.
	int failed = -1;
	REQUIRE(ctx.init_attach_ctx_from_handlers(manager, config,
						  &failed) == 0);
	REQUIRE(failed == 2);
	REQUIRE(ctx.find_instantiated_prog(0) != nullptr);
	REQUIRE(count_aggregate_warnings() == 1);

	// 2) After the failing handlers are removed and the context is
	// reset, a fresh scan reports zero failures and emits no new
	// aggregate warning.
	manager->clear_id_at(1, segment);
	manager->clear_id_at(2, segment);
	ctx.reset_instantiated_state();
	failed = -1;
	REQUIRE(ctx.init_attach_ctx_from_handlers(manager, config,
						  &failed) == 0);
	REQUIRE(failed == 0);
	REQUIRE(count_aggregate_warnings() == 1);

	// 3) The default nullptr output argument keeps the call working.
	REQUIRE(ctx.init_attach_ctx_from_handlers(manager, config) == 0);
	REQUIRE(count_aggregate_warnings() == 1);

	ctx.destroy_all_attach_links();
	ctx.reset_instantiated_state();
	manager->clear_all(segment);
	segment.destroy_ptr(manager);
}

// A program whose load fails (here: it calls a helper that was never
// registered) must not stay in the instantiated program table, so
// find_instantiated_prog() never hands out an unloaded program.
TEST_CASE("Failed program load leaves no instantiated program")
{
	const std::string name =
		"bpftime_attach_failed_load_" + std::to_string(getpid());
	::shm_remove remover{ std::string(name) };
	managed_shared_memory segment(create_only, name.c_str(), 1 << 20);
	auto *manager = segment.construct<handler_manager>("manager")(segment, 4);
	REQUIRE(manager != nullptr);

	const ebpf_inst code[] = {
		{ .code = 0x85, .dst_reg = 0, .src_reg = 0, .off = 0, .imm = 99999 },
		{ .code = 0x95, .dst_reg = 0, .src_reg = 0, .off = 0, .imm = 0 },
	};
	REQUIRE(manager->set_handler(0,
				     bpf_prog_handler(segment, code, 2, "bad", 0),
				     segment) == 0);

	runtime_config config;
	config.set_vm_name(DEFAULT_VM_NAME);
	runtime_config global_config;
	global_config.set_vm_name(DEFAULT_VM_NAME);
	bpftime::shm_holder.global_shared_memory.set_runtime_config(
		std::move(global_config));

	bpf_attach_ctx ctx;
	int failed = -1;
	REQUIRE(ctx.init_attach_ctx_from_handlers(manager, config,
						  &failed) == 0);
	REQUIRE(failed == 1);
	REQUIRE(ctx.find_instantiated_prog(0) == nullptr);

	ctx.reset_instantiated_state();
	manager->clear_all(segment);
	segment.destroy_ptr(manager);
}

// The attach context tables hold BPFTIME_MAX_INSTANTIATED_HANDLERS ids per
// process. A larger BPFTIME_MAX_FD_COUNT is clamped to that capacity with a
// warning, so every handler id the shared table can hand out can attach.
TEST_CASE("BPFTIME_MAX_FD_COUNT is clamped to the attach context capacity")
{
	const std::string name =
		"bpftime_attach_fd_clamp_" + std::to_string(getpid());
	const char *old_env = getenv("BPFTIME_MAX_FD_COUNT");
	const std::string saved = old_env ? old_env : "";
	struct env_restore {
		bool had;
		const std::string &value;
		~env_restore()
		{
			if (had)
				setenv("BPFTIME_MAX_FD_COUNT", value.c_str(), 1);
			else
				unsetenv("BPFTIME_MAX_FD_COUNT");
		}
	} restore_env{ old_env != nullptr, saved };
	REQUIRE(setenv("BPFTIME_MAX_FD_COUNT", "10000", 1) == 0);
	std::ostringstream logs;
	logger_restore_guard restore_logger(spdlog::default_logger());
	auto logger = std::make_shared<spdlog::logger>(
		"attach_fd_clamp",
		std::make_shared<spdlog::sinks::ostream_sink_mt>(logs));
	logger->set_pattern("%v");
	spdlog::set_default_logger(logger);
	::shm_remove remover{ std::string(name) };
	bpftime_shm shm(name.c_str(), shm_open_type::SHM_REMOVE_AND_CREATE);
	REQUIRE(logs.str().find("BPFTIME_MAX_FD_COUNT value 10000 exceeds maximum " +
				std::to_string(BPFTIME_MAX_INSTANTIATED_HANDLERS)) !=
		std::string::npos);
	const handler_manager *manager = shm.get_manager();
	REQUIRE(manager->size() == BPFTIME_MAX_INSTANTIATED_HANDLERS);

	const int last = (int)BPFTIME_MAX_INSTANTIATED_HANDLERS - 1;
	const ebpf_inst code[] = {
		{ .code = 0xb7, .dst_reg = 0, .src_reg = 0, .off = 0, .imm = 0 },
		{ .code = 0x95, .dst_reg = 0, .src_reg = 0, .off = 0, .imm = 0 },
	};
	REQUIRE(shm.add_bpf_prog(last + 1, code, 2, "prog", 0) < 0);
	REQUIRE(shm.add_bpf_prog(last, code, 2, "prog", 0) == last);
	runtime_config config;
	config.set_vm_name(DEFAULT_VM_NAME);
	bpf_attach_ctx ctx;
	int failed = 0;
	REQUIRE(ctx.init_attach_ctx_from_handlers(manager, config,
						  &failed) == 0);
	REQUIRE(failed == 0);
	REQUIRE(ctx.find_instantiated_prog(last) != nullptr);
	ctx.reset_instantiated_state();
}
