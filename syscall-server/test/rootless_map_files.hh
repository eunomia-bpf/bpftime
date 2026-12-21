/* SPDX-License-Identifier: MIT */
#pragma once
#include <climits>
#include <cstdio>
#include <optional>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>

namespace bpftime::rootless {
struct fixed_path {
	char buf[PATH_MAX]{};
	const char *c_str() const noexcept { return buf; }
	const char *data() const noexcept { return buf; }
	size_t size() const noexcept { return std::string_view(buf).size(); }
	operator std::string_view() const noexcept { return buf; }
	bool operator==(std::string_view s) const noexcept { return s == buf; }
};
struct mapped_file_resolution {
	fixed_path logical_path, accessible_path;
};

extern "C" {
bool parse_map_files_path(const char *, pid_t &, unsigned long long &,
			  unsigned long long &);
bool bpftime_resolve_file(const char *, mapped_file_resolution &);
int open_map_files(const char *, int, mode_t);
FILE *fopen_map_files(const char *, const char *);
}
inline bool is_map_files_path(const char *path)
{
	pid_t pid;
	unsigned long long start, end;
	return parse_map_files_path(path, pid, start, end);
}
inline std::optional<mapped_file_resolution> resolve_map_files_path(const char *path)
{
	mapped_file_resolution result;
	if (bpftime_resolve_file(path, result))
		return result;
	return {};
}

namespace detail {
struct file_id { dev_t dev; ino_t ino; };
extern "C" int bpftime_pick_file(int, const struct stat *, const struct stat *, file_id);
inline std::optional<std::string_view>
select_accessible_path(std::string_view logical, std::string_view root,
		       int rc, const struct stat *st, int local_rc,
		       const struct stat *local, ino_t ino, dev_t dev)
{
	switch (bpftime_pick_file(rc, st, local_rc ? nullptr : local, {dev, ino})) {
	case 1: return root;
	case 2: return logical;
	default: return {};
	}
}
} // namespace detail
} // namespace bpftime::rootless
