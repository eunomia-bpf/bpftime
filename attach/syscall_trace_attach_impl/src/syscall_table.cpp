/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "syscall_table.hpp"
#include "platform_utils.hpp"
#include "spdlog/spdlog.h"
#include <filesystem>
#include <fstream>
#include <map>
#include <syscall_id_list.h>
static const char *SYSCALL_TRACEPOINT_ROOT =
	"/sys/kernel/tracing/events/syscalls";
static const char *TRACEPOINT_ROOT = "/sys/kernel/tracing/events";

static bpftime::attach::syscall_id_pair generate_syscall_id_table()
{
	// Some syscalls have different name between tracepoint name and syscall
	// name Here maintains a mapping from syscall name to tracepoint name
	// Syscall name comes from  /usr/include/asm/unistd_64.h, while
	// tracepoint name comes from /sys/kernel/tracing/events/syscalls/ Don't
	// use static variable. Avoid global variable initializing issues.
	const std::map<std::string, std::string> syscall_name_patch{
		{ "umount2", "umount" }
	};
	bpftime::attach::syscall_name_to_id_table ret1;
	bpftime::attach::syscall_id_to_name_table ret2;
	std::istringstream ss(table);
	while (ss) {
		std::string name;
		int id;
		ss >> name >> id;
		if (auto itr = syscall_name_patch.find(name);
		    itr != syscall_name_patch.end()) {
			SPDLOG_DEBUG("Patched syscall name {} to {}", name,
				     itr->second);
			name = itr->second;
		}
		ret1[name] = id;
		ret2[id] = name;
	}
	return { ret1, ret2 };
}
namespace bpftime
{

namespace attach
{
const syscall_id_pair &get_global_syscall_id_table()
{
	// Intentionally leaked: a function-local static registers an
	// __cxa_atexit exit-time destructor, while this table is
	// process-lifetime.
	static const syscall_id_pair *value =
		new syscall_id_pair(generate_syscall_id_table());
	return *value;
}

const syscall_tracepoint_table &get_global_syscall_tracepoint_name_table()
{
	static const syscall_tracepoint_table *value =
		new syscall_tracepoint_table(
			create_syscall_tracepoint_id_table());
	return *value;
}

syscall_tracepoint_table create_syscall_tracepoint_id_table()
{
	syscall_tracepoint_table result;
	std::error_code error;
	if (!std::filesystem::is_directory(SYSCALL_TRACEPOINT_ROOT, error)) {
		SPDLOG_DEBUG("Syscall tracepoint root {} is unavailable: {}",
			     SYSCALL_TRACEPOINT_ROOT, error.message());
		const auto add_synthetic = [&](const std::string &name,
					       const std::string &mapped_name) {
			std::string path = std::string(TRACEPOINT_ROOT) + "/" +
					   name + "/id";
			result[rootless::synthetic_tracepoint_id(path)] = mapped_name;
		};
		for (const auto &[name, unused] :
		     get_global_syscall_id_table().first) {
			(void)unused;
			add_synthetic("syscalls/sys_enter_" + name,
				      "sys_enter_" + name);
			add_synthetic("syscalls/sys_exit_" + name,
				      "sys_exit_" + name);
		}
		add_synthetic("raw_syscalls/sys_enter", GLOBAL_SYS_ENTER_NAME);
		add_synthetic("raw_syscalls/sys_exit", GLOBAL_SYS_EXIT_NAME);
		add_synthetic("sched/sched_process_fork",
			      SCHED_PROCESS_FORK_NAME);
		add_synthetic("sched/sched_process_exec",
			      SCHED_PROCESS_EXEC_NAME);
		add_synthetic("sched/sched_process_exit",
			      SCHED_PROCESS_EXIT_NAME);
		return result;
	}
	// Returns -1 when the id file cannot be opened or parsed instead of
	// throwing: a missing tracefs entry must degrade table construction,
	// not propagate an exception out of the attach path.
	const auto read_id = [&](std::filesystem::path tp_dir) -> int32_t {
		const auto &id_file = tp_dir.append("id");
		SPDLOG_TRACE("Reading tracepoint id from {}", id_file.string());
		std::ifstream id_ifs(id_file);
		if (!id_ifs.is_open()) {
			SPDLOG_ERROR("Unable to open & read {}",
				     id_file.c_str());
			return -1;
		}
		int32_t id = -1;
		id_ifs >> id;
		if (id_ifs.fail()) {
			SPDLOG_ERROR("Unable to parse tracepoint id in {}",
				     id_file.c_str());
			return -1;
		}
		return id;
	};
	const auto add_entry = [&](int32_t id,
				   const std::string &tp_name) {
		if (id >= 0)
			result[id] = tp_name;
	};
	std::error_code iter_error;
	std::filesystem::directory_iterator it(SYSCALL_TRACEPOINT_ROOT,
					       iter_error);
	const std::filesystem::directory_iterator end;
	for (; !iter_error && it != end; it.increment(iter_error)) {
		const auto &entry = *it;
		std::error_code entry_error;
		if (entry.is_directory(entry_error) && !entry_error) {
			auto curr_path = entry.path();
			auto tp_name = curr_path.filename();
			add_entry(read_id(curr_path), tp_name);
		}
	}
	add_entry(read_id(std::filesystem::path(TRACEPOINT_ROOT)
				  .append("raw_syscalls")
				  .append("sys_enter")),
		  GLOBAL_SYS_ENTER_NAME);
	add_entry(read_id(std::filesystem::path(TRACEPOINT_ROOT)
				  .append("raw_syscalls")
				  .append("sys_exit")),
		  GLOBAL_SYS_EXIT_NAME);
	add_entry(read_id(std::filesystem::path(TRACEPOINT_ROOT)
				  .append("sched")
				  .append(SCHED_PROCESS_FORK_NAME)),
		  SCHED_PROCESS_FORK_NAME);
	add_entry(read_id(std::filesystem::path(TRACEPOINT_ROOT)
				  .append("sched")
				  .append(SCHED_PROCESS_EXEC_NAME)),
		  SCHED_PROCESS_EXEC_NAME);
	add_entry(read_id(std::filesystem::path(TRACEPOINT_ROOT)
				  .append("sched")
				  .append(SCHED_PROCESS_EXIT_NAME)),
		  SCHED_PROCESS_EXIT_NAME);

	return result;
}
} // namespace attach
} // namespace bpftime

#include <bpftime_attach_rs.h>
#include <cstring>
extern "C" int32_t bpftime_attach_lookup_syscall(int32_t op, int32_t id, const uint8_t *text, char *out, size_t cap) noexcept
{
	using namespace bpftime::attach;
	const auto &ids = get_global_syscall_id_table();
	if (op == 0) {
		for (const auto &[name, nr] : ids.first)
			if (name == reinterpret_cast<const char *>(text)) return nr;
		return -1;
	}
	if (op == 2) return ids.second.contains(id);
	auto it = get_global_syscall_tracepoint_name_table().find(id);
	if (it == get_global_syscall_tracepoint_name_table().end()) return 0;
	if (!out) return static_cast<int32_t>(it->second.size() + 1);
	if (it->second.size() + 1 > cap) return 0;
	std::memcpy(out, it->second.c_str(), it->second.size() + 1);
	return 1;
}
