/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_shm.hpp"
#include <ebpf-vm.h>
#include "handler/epoll_handler.hpp"
#include "handler/perf_event_handler.hpp"
#include "spdlog/spdlog.h"
#include <bpftime_shm_internal.hpp>
#include <cstdio>
#if __linux__
#include <sys/epoll.h>
#elif __APPLE__
#include "bpftime_epoll.h"
#endif
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>
#include <variant>
#include <fstream>
#include <json.hpp>
#include "bpftime_shm_json.hpp"

using namespace bpftime;
using json = nlohmann::json;
using namespace std;

static json bpf_map_attr_to_json(const bpf_map_attr &attr)
{
	json j;
	j["map_type"] = attr.type;
	j["key_size"] = attr.key_size;
	j["value_size"] = attr.value_size;
	j["max_entries"] = attr.max_ents;
	j["flags"] = attr.flags;
	j["ifindex"] = attr.ifindex;
	j["btf_vmlinux_value_type_id"] = attr.btf_vmlinux_value_type_id;
	j["btf_id"] = attr.btf_id;
	j["btf_key_type_id"] = attr.btf_key_type_id;
	j["btf_value_type_id"] = attr.btf_value_type_id;
	j["map_extra"] = attr.map_extra;

	j["kernel_bpf_map_id"] = attr.kernel_bpf_map_id;
	return j;
}

static bpf_map_attr json_to_bpf_map_attr(const json &j)
{
	bpf_map_attr attr;
	attr.type = j["map_type"];
	attr.key_size = j["key_size"];
	attr.value_size = j["value_size"];
	attr.max_ents = j["max_entries"];
	attr.flags = j["flags"];
	attr.ifindex = j["ifindex"];
	attr.btf_vmlinux_value_type_id = j["btf_vmlinux_value_type_id"];
	attr.btf_id = j["btf_id"];
	attr.btf_key_type_id = j["btf_key_type_id"];
	attr.btf_value_type_id = j["btf_value_type_id"];
	attr.map_extra = j["map_extra"];

	attr.kernel_bpf_map_id = j["kernel_bpf_map_id"];
	return attr;
}

static json
bpf_perf_event_handler_attr_to_json(const bpf_perf_event_handler &handler)
{
	json j;
	j["type"] = handler.type;
	if (std::holds_alternative<uprobe_perf_event_data>(handler.data)) {
		auto &data = std::get<uprobe_perf_event_data>(handler.data);
		j["data_type"] = "uprobe_perf_event_data";
		j["offset"] = data.offset;
		j["pid"] = data.pid;
		j["ref_ctr_off"] = data.ref_ctr_off;
		j["_module_name"] = data._module_name;
	} else if (std::holds_alternative<tracepoint_perf_event_data>(
			   handler.data)) {
		auto &data = std::get<tracepoint_perf_event_data>(handler.data);
		j["data_type"] = "tracepoint_perf_event_data";
		j["pid"] = data.pid;
		j["tracepoint_id"] = data.tracepoint_id;
	} else if (std::holds_alternative<software_perf_event_shared_ptr>(
			   handler.data)) {
		j["data_type"] = "software_perf_event_shared_ptr";
		auto &data =
			std::get<software_perf_event_shared_ptr>(handler.data);
		j["cpu"] = data->cpu;
		j["config"] = data->config;
		j["sample_type"] = data->sample_type;
	}

	return j;
}

extern "C" int bpftime_import_global_shm_from_json(const char *filename)
{
	return bpftime_import_shm_from_json(shm_holder.global_shared_memory,
					    filename);
}

static int import_shm_handler_from_json(bpftime_shm &shm, json value, int fd)
{
	std::string handler_type = value["type"];
	SPDLOG_INFO("import handler type {} fd {}", handler_type, fd);
	if (handler_type == "bpf_prog_handler") {
		std::string insns_str = value["attr"]["insns"];
		std::string name = value["name"];
		int type = value["attr"]["type"];
		int cnt = value["attr"]["cnt"];
		std::vector<ebpf_inst> insns;
		insns.resize(cnt);
		int res =
			hex_string_to_buffer(insns_str,
					     (unsigned char *)insns.data(),
					     insns.size() * sizeof(ebpf_inst));
		if (res < 0) {
			SPDLOG_ERROR("Failed to parse insns in json");
			return -1;
		}
		if (shm.add_bpf_prog(fd, insns.data(), cnt, name.c_str(),
				     type) < 0) {
			SPDLOG_ERROR("Failed to add bpf program at fd {}", fd);
			return -1;
		}
		for (int perf_fd : value["attr"]["attach_fds"]) {
			if (shm.add_bpf_prog_attach_target(perf_fd, fd, {}) <
			    0) {
				SPDLOG_ERROR(
					"Failed to attach perf fd {} to prog fd {}",
					perf_fd, fd);
				return -1;
			}
		}
	} else if (handler_type == "bpf_map_handler") {
		std::string name = value["name"];
		bpf_map_attr attr = json_to_bpf_map_attr(value["attr"]);
		if (shm.add_bpf_map(fd, name.c_str(), attr) < 0) {
			SPDLOG_ERROR("Failed to add bpf map at fd {}", fd);
			return -1;
		}
	} else if (handler_type == "bpf_perf_event_handler") {
		int type = value["attr"]["type"];
		int pid = value["attr"]["pid"];
		int tracepoint_id = 0;
		if ((bpf_event_type)type ==
		    bpf_event_type::PERF_TYPE_TRACEPOINT)
			tracepoint_id = value["attr"]["tracepoint_id"];
		int add_res = 0;
		switch ((bpf_event_type)type) {
		case bpf_event_type::BPF_TYPE_UPROBE: {
			int ref_ctr_off = value["attr"]["ref_ctr_off"];
			int offset = value["attr"]["offset"];
			std::string _module_name =
				value["attr"]["_module_name"];
			add_res = shm.add_uprobe(fd, pid, _module_name.c_str(),
						 offset, false, ref_ctr_off);
			break;
		}
		case bpf_event_type::BPF_TYPE_URETPROBE: {
			int ref_ctr_off = value["attr"]["ref_ctr_off"];
			int offset = value["attr"]["offset"];
			std::string _module_name =
				value["attr"]["_module_name"];
			add_res = shm.add_uprobe(fd, pid, _module_name.c_str(),
						 offset, true, ref_ctr_off);
			break;
		}
		case bpf_event_type::PERF_TYPE_TRACEPOINT:
			add_res = shm.add_tracepoint(fd, pid, tracepoint_id);
			break;
		case bpf_event_type::BPF_TYPE_UPROBE_OVERRIDE: {
			int offset = value["attr"]["offset"];
			std::string _module_name =
				value["attr"]["_module_name"];
			add_res = shm.add_uprobe_override(
				fd, pid, _module_name.c_str(), offset, false);
			break;
		}
		case bpf_event_type::PERF_TYPE_SOFTWARE: {
			int cpu = value["attr"]["cpu"];
			int32_t sample_type = value["attr"]["sample_type"];
			int64_t config = value["attr"]["config"];
			add_res = shm.add_software_perf_event(
				fd, cpu, sample_type, config);
			break;
		}
		default:
			SPDLOG_ERROR("Unsupported perf event type {}", type);
			return -1;
		}
		if (add_res < 0) {
			SPDLOG_ERROR("Failed to add perf event at fd {}", fd);
			return -1;
		}
		if (value["enabled"] && shm.perf_event_enable(fd) < 0) {
			SPDLOG_ERROR("Failed to enable perf event at fd {}",
				     fd);
			return -1;
		}
	} else if (handler_type == "bpf_link_handler") {
		unsigned int prog_fd = value["attr"]["prog_fd"];
		unsigned int target_fd = value["attr"]["target_fd"];
		bpf_link_create_args args = {
			.prog_fd = prog_fd,
			.target_fd = target_fd,
		};
		if (shm.add_bpf_link(fd, &args) < 0) {
			SPDLOG_ERROR("Failed to add bpf link at fd {}", fd);
			return -1;
		}
	} else {
		SPDLOG_ERROR("Unsupported handler type {}", handler_type);
		return -1;
	}
	return 0;
}

int bpftime::bpftime_import_shm_handler_from_json(bpftime_shm &shm, int fd,
						  const char *json_string)
{
	shm_write_window_guard shm_window(shm);
	json j = json::parse(json_string);
	return import_shm_handler_from_json(shm, j, fd);
}

extern "C" int bpftime_import_shm_handler_from_json(int fd,
						    const char *json_string)
{
	return bpftime::bpftime_import_shm_handler_from_json(
		shm_holder.global_shared_memory, fd, json_string);
}

int bpftime::bpftime_import_shm_from_json(bpftime_shm &shm,
					  const char *filename)
{
	shm_write_window_guard shm_window(shm);
	ifstream file(filename);
	json j;
	file >> j;
	file.close();
	// A link handler refers to the program and perf event it attaches, and
	// a program handler refers to its perf attach targets. Keys are ordered
	// by fd, which does not follow those dependencies, so import every
	// handler that others may refer to first and the links afterwards.
	std::vector<std::pair<int, json>> handlers;
	for (auto &[key, value] : j.items()) {
		handlers.emplace_back(std::stoi(key), value);
	}
	auto is_link = [](const json &value) {
		return value.value("type", "") == "bpf_link_handler";
	};
	std::stable_sort(handlers.begin(), handlers.end(),
			 [&](const auto &a, const auto &b) {
				 return !is_link(a.second) && is_link(b.second);
			 });
	for (auto &[fd, value] : handlers) {
		SPDLOG_INFO("import handler fd {} {}", fd, value.dump());
		int res = import_shm_handler_from_json(shm, value, fd);
		if (res < 0) {
			SPDLOG_ERROR("Failed to import handler from json");
			return -1;
		}
	}
	return 0;
}

extern "C" int bpftime_export_global_shm_to_json(const char *filename)
{
	return bpftime_export_shm_to_json(shm_holder.global_shared_memory,
					  filename);
}

// Write every byte of payload, retrying on EINTR and short writes.
static int write_all(int fd, const std::string &payload)
{
	for (std::size_t off = 0; off < payload.size();) {
		ssize_t n = ::write(fd, payload.data() + off,
				    payload.size() - off);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0) {
			if (n == 0)
				errno = EIO;
			return -1;
		}
		off += static_cast<std::size_t>(n);
	}
	return 0;
}

// stat() follows symlinks, so renaming over the link path would replace the
// link itself. Resolve it first and export through to the real target.
static int resolve_export_target(const char *filename, std::string &resolved)
{
	struct stat lst {};
	if (::lstat(filename, &lst) != 0 || !S_ISLNK(lst.st_mode)) {
		resolved = filename;
		return 0;
	}
	if (char *rp = ::realpath(filename, nullptr)) {
		resolved = rp;
		::free(rp);
		return 0;
	}
	if (errno != ENOENT) {
		SPDLOG_ERROR("Failed to resolve {}: {}", filename,
			     strerror(errno));
		return -1;
	}
	// A dangling link has no canonical path, so walk its chain by hand.
	resolved = filename;
	for (int hops = 0; hops < 40; hops++) {
		char buf[4096];
		ssize_t n = ::readlink(resolved.c_str(), buf, sizeof(buf));
		if (n <= 0 || static_cast<std::size_t>(n) >= sizeof(buf)) {
			if (n == 0)
				errno = EINVAL;
			SPDLOG_ERROR("readlink({}): {}", resolved,
				     strerror(errno));
			return -1;
		}
		std::string next(buf, static_cast<std::size_t>(n));
		if (next[0] != '/') {
			const auto slash = resolved.find_last_of('/');
			next.insert(0, resolved.substr(
					      0, slash == std::string::npos ?
							 0 :
							 slash + 1));
		}
		struct stat nst {};
		if (::lstat(next.c_str(), &nst) == 0 && S_ISLNK(nst.st_mode)) {
			resolved = next;
			continue;
		}
		// The target exists or is missing: canonicalize its parent so
		// the temporary and the rename land in the real directory.
		const auto slash = next.find_last_of('/');
		const std::string parent = slash == std::string::npos ?
						   std::string(".") :
						   next.substr(0, slash);
		const std::string leaf = slash == std::string::npos ?
						 next :
						 next.substr(slash + 1);
		char *rp = ::realpath(parent.c_str(), nullptr);
		if (!rp) {
			if (errno != ENOENT) {
				SPDLOG_ERROR("realpath({}): {}", parent,
					     strerror(errno));
				return -1;
			}
			resolved = next;
			return 0;
		}
		resolved = std::string(rp) + "/" + leaf;
		::free(rp);
		return 0;
	}
	errno = ELOOP;
	SPDLOG_ERROR("Too many symlinks resolving {}", filename);
	return -1;
}

// Create the sibling temporary used for the final rename. open() sets
// O_CLOEXEC atomically and the caller's umask filters create_mode.
static int open_sibling_temp(const std::string &target_path,
			     mode_t create_mode, std::string &tmp_path)
{
	static std::atomic<unsigned long> seq{ 0 };
	const auto slash = target_path.find_last_of('/');
	const std::string dir = slash == std::string::npos ?
					std::string() :
					target_path.substr(0, slash + 1);
	for (int attempt = 0; attempt < 64; attempt++) {
		tmp_path = dir + ".bpftime-export-" +
			   std::to_string(::getpid()) + "-" +
			   std::to_string(seq.fetch_add(
				   1, std::memory_order_relaxed));
		int fd = ::open(tmp_path.c_str(),
				O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
				create_mode);
		if (fd >= 0)
			return fd;
		if (errno != EEXIST)
			break;
	}
	SPDLOG_ERROR("Failed to create a temporary next to {}: {}",
		     target_path, strerror(errno));
	return -1;
}

int bpftime::bpftime_export_shm_to_json(const bpftime_shm &shm,
					const char *filename)
{
	// Validate before touching the filesystem: a failed export must leave
	// an existing target byte-for-byte and mode-for-mode intact.
	if (filename == nullptr || filename[0] == '\0') {
		SPDLOG_ERROR("Invalid JSON export filename");
		return -1;
	}
	const handler_manager *manager = shm.get_manager();
	if (!manager) {
		SPDLOG_ERROR("No manager found in the shared memory");
		return -1;
	}
	json j;
	for (std::size_t i = 0; i < manager->size(); i++) {
		// skip uninitialized handlers
		if (!manager->is_allocated(i)) {
			continue;
		}
		auto &handler = manager->get_handler(i);
		// load the bpf prog
		if (std::holds_alternative<bpf_prog_handler>(handler)) {
			auto &prog_handler =
				std::get<bpf_prog_handler>(handler);
			const ebpf_inst *insns = prog_handler.insns.data();
			size_t cnt = prog_handler.insns.size();
			const char *name = prog_handler.name.c_str();
			// record the prog into json, key is the index of the
			// prog
			json attr = { { "type", prog_handler.type },
				      { "insns",
					buffer_to_hex_string(
						(const unsigned char *)insns,
						sizeof(ebpf_inst) * cnt) },
				      { "cnt", cnt } };
			j[std::to_string(i)] =
				json{ { "type", "bpf_prog_handler" },
				      { "attr", attr },
				      { "name", name } };
			// append attach fds to the json
			SPDLOG_INFO("find prog fd={} name={}", i,
				    prog_handler.name);
		} else if (std::holds_alternative<bpf_map_handler>(handler)) {
			auto &map_handler = std::get<bpf_map_handler>(handler);
			const char *name = map_handler.name.c_str();
			SPDLOG_INFO("bpf_map_handler name={} found at {}", name,
				    i);
			bpf_map_attr attr = map_handler.attr;
			j[std::to_string(i)] = { { "type", "bpf_map_handler" },
						 { "name", name },
						 { "attr", bpf_map_attr_to_json(
								   attr) } };
		} else if (std::holds_alternative<bpf_perf_event_handler>(
				   handler)) {
			auto &perf_handler =
				std::get<bpf_perf_event_handler>(handler);
			j[std::to_string(i)] = {
				{ "type", "bpf_perf_event_handler" },
				{ "attr", bpf_perf_event_handler_attr_to_json(
						  perf_handler) },
				{ "enabled", perf_handler.enabled }
			};
			SPDLOG_INFO("bpf_perf_event_handler found at {}", i);
		} else if (std::holds_alternative<epoll_handler>(handler)) {
			auto &h = std::get<epoll_handler>(handler);
			j[std::to_string(i)] = { { "type", "epoll_handler" } };
			SPDLOG_INFO("epoll_handler found at {}", i);
		} else if (std::holds_alternative<bpf_link_handler>(handler)) {
			auto &h = std::get<bpf_link_handler>(handler);
			j[std::to_string(i)] = {
				{ "type", "bpf_link_handler" },
				{ "attr",
				  { { "prog_fd", h.prog_id },
				    { "target_fd", h.attach_target_id } } }
			};
			SPDLOG_INFO(
				"bpf_link_handler found at {}，link {} -> {}",
				i, h.args.prog_fd, h.args.target_fd);
		} else if (std::holds_alternative<memfd_handler>(handler)) {
			auto &h = std::get<memfd_handler>(handler);
			j[std::to_string(i)] = { { "type", "memfd_handler" },
						 { "attr",
						   { { "flags", h.flags },
						     { "name", h.name } } } };

		} else {
			SPDLOG_ERROR("Unsupported handler type {}",
				     handler.index());
			return -1;
		}
	}
	// Serialize in memory so a failure never truncates the target.
	const std::string payload = j.dump(4);

	std::string resolved;
	if (resolve_export_target(filename, resolved) != 0)
		return -1;
	struct stat st {};
	const bool target_exists = ::stat(resolved.c_str(), &st) == 0;
	if (target_exists && S_ISDIR(st.st_mode)) {
		SPDLOG_ERROR("Refusing to export JSON over directory {}",
			     resolved);
		return -1;
	}
	if (target_exists && !S_ISREG(st.st_mode)) {
		// FIFOs and devices cannot be renamed: write in place.
		int fd = ::open(resolved.c_str(), O_WRONLY | O_CLOEXEC);
		if (fd < 0) {
			SPDLOG_ERROR("Failed to open {}: {}", resolved,
				     strerror(errno));
			return -1;
		}
		int saved_errno = write_all(fd, payload) == 0 ? 0 : errno;
		if (::close(fd) != 0 && saved_errno == 0)
			saved_errno = errno;
		if (saved_errno != 0) {
			SPDLOG_ERROR("Failed to write JSON to {}: {}",
				     resolved, strerror(saved_errno));
			return -1;
		}
		return 0;
	}

	// Write a sibling temporary, then rename it over the target so readers
	// see either the old or the new complete file. A new target is created
	// as 0666 so the caller's umask picks its mode; an existing regular
	// file starts private at 0600 and gets its own mode before the rename.
	// Directory fsync for crash durability is a separate contract.
	std::string tmp_path;
	int fd = open_sibling_temp(
		resolved,
		target_exists ? static_cast<mode_t>(0600) :
				static_cast<mode_t>(0666),
		tmp_path);
	if (fd < 0)
		return -1;
	int saved_errno = 0;
	if (target_exists &&
	    ::fchmod(fd, static_cast<mode_t>(st.st_mode & 0777)) != 0) {
		saved_errno = errno;
	} else if (write_all(fd, payload) != 0) {
		saved_errno = errno;
	} else if (::close(fd) != 0) {
		saved_errno = errno;
		fd = -1;
	} else {
		fd = -1;
		if (::rename(tmp_path.c_str(), resolved.c_str()) == 0)
			return 0;
		saved_errno = errno;
	}
	if (fd >= 0)
		::close(fd);
	::unlink(tmp_path.c_str());
	SPDLOG_ERROR("Export to {} failed: {}", resolved,
		     strerror(saved_errno));
	return -1;
}
