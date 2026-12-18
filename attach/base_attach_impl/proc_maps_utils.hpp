/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_ATTACH_PROC_MAPS_UTILS_HPP
#define _BPFTIME_ATTACH_PROC_MAPS_UTILS_HPP

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <spdlog/spdlog.h>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#if __linux__
#include <sys/sysmacros.h>
#elif __APPLE__
#include <libproc.h>
#endif

namespace bpftime::attach::proc_maps
{
inline std::string get_executable_path()
{
	char exec_path[PATH_MAX] = { 0 };
#if __linux__
	ssize_t len =
		readlink("/proc/self/exe", exec_path, sizeof(exec_path) - 1);
	if (len != -1) {
		exec_path[len] = '\0';
		SPDLOG_INFO("Executable path: {}", exec_path);
	} else {
		SPDLOG_ERROR("Error retrieving executable path: {}", errno);
	}
#elif __APPLE__
	pid_t pid = getpid();
	if (proc_pidpath(pid, exec_path, sizeof(exec_path)) > 0) {
		SPDLOG_INFO("Executable path: {}", exec_path);
	} else {
		SPDLOG_ERROR("Error retrieving executable path: {}", errno);
	}
#endif
	return exec_path;
}

inline std::string unescape_proc_path(std::string_view path)
{
	std::string result;
	result.reserve(path.size());
	for (size_t i = 0; i < path.size(); i++) {
		if (path[i] == '\\' && i + 3 < path.size() &&
		    path[i + 1] >= '0' && path[i + 1] <= '7' &&
		    path[i + 2] >= '0' && path[i + 2] <= '7' &&
		    path[i + 3] >= '0' && path[i + 3] <= '7') {
			result.push_back((char)((path[i + 1] - '0') * 64 +
						(path[i + 2] - '0') * 8 +
						path[i + 3] - '0'));
			i += 3;
		} else {
			result.push_back(path[i]);
		}
	}
	return result;
}

inline std::optional<std::string>
resolve_mapped_module_path(std::string_view module_name)
{
#if __linux__
	std::string name(module_name);
	unsigned pid = 0;
	unsigned long long wanted_start = 0, wanted_end = 0;
	int consumed = 0;
	if (sscanf(name.c_str(), "/proc/%u/map_files/%llx-%llx%n", &pid,
		   &wanted_start, &wanted_end, &consumed) != 3 ||
	    consumed != static_cast<int>(name.size()))
		return name;
	if ((pid_t)pid != getpid() || wanted_start >= wanted_end)
		return {};

	std::ifstream maps("/proc/self/maps");
	std::string line;
	while (std::getline(maps, line)) {
		unsigned long long start, end, offset, inode;
		unsigned dev_major, dev_minor;
		char permissions[5] = {};
		int path_offset = 0;
		if (sscanf(line.c_str(), "%llx-%llx %4s %llx %x:%x %llu %n",
			   &start, &end, permissions, &offset, &dev_major,
			   &dev_minor, &inode, &path_offset) != 7 ||
		    end <= wanted_start || start >= wanted_end)
			continue;
		std::string path =
			unescape_proc_path(std::string_view(line).substr(path_offset));
		struct stat st = {};
		if (path.empty() || path.front() != '/' ||
		    path.ends_with(" (deleted)") ||
		    stat(path.c_str(), &st) != 0 ||
		    (inode != 0 && st.st_ino != inode) ||
		    major(st.st_dev) != dev_major ||
		    minor(st.st_dev) != dev_minor)
			return {};
		return path;
	}
	return {};
#else
	return std::string(module_name);
#endif
}

#if __linux__
// Mirror Linux kernel/events/uprobes.c offset_to_vaddr(): find the executable
// file-backed VMA for `target_path` in /proc/self/maps covering `file_offset`,
// and translate to vma_start + (file_offset - vma_pgoff).
inline void *resolve_exec_vma_by_file_offset(const std::string &target_path,
					     uintptr_t file_offset)
{
	struct stat target_st = {};
	const bool have_target_st = !target_path.empty() &&
				    stat(target_path.c_str(), &target_st) == 0;
	std::ifstream maps("/proc/self/maps");
	std::string line;
	while (std::getline(maps, line)) {
		unsigned long long start = 0, end = 0, pgoff = 0, inode = 0;
		unsigned dev_major = 0, dev_minor = 0;
		char perms[5] = {};
		int path_offset = 0;
		if (sscanf(line.c_str(), "%llx-%llx %4s %llx %x:%x %llu %n",
			   &start, &end, perms, &pgoff, &dev_major, &dev_minor,
			   &inode, &path_offset) != 7)
			continue;
		if (perms[2] != 'x' || end <= start)
			continue;
		if (file_offset < pgoff || file_offset - pgoff >= end - start)
			continue;
		std::string path =
			unescape_proc_path(std::string_view(line).substr(path_offset));
		if (path.empty() || path.front() != '/' ||
		    path.ends_with(" (deleted)"))
			continue;
		bool matched = (path == target_path);
		if (!matched && have_target_st && inode != 0 &&
		    inode == target_st.st_ino &&
		    dev_major == major(target_st.st_dev) &&
		    dev_minor == minor(target_st.st_dev)) {
			matched = true;
		}
		if (!matched && have_target_st) {
			std::error_code ec;
			if (std::filesystem::equivalent(path, target_path,
							ec) &&
			    !ec)
				matched = true;
		}
		if (matched) {
			return reinterpret_cast<void *>(
				static_cast<uintptr_t>(start) +
				(file_offset - static_cast<uintptr_t>(pgoff)));
		}
	}
	return nullptr;
}
#endif
} // namespace bpftime::attach::proc_maps

#endif
