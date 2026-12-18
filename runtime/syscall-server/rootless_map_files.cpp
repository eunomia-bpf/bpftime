/* SPDX-License-Identifier: MIT */
#include "rootless_map_files.hpp"
#include "seccomp_raw_syscall.hpp"
#include <cerrno>
#include <cstring>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <sys/syscall.h>

namespace bpftime
{
namespace rootless
{

namespace
{

int raw_openat(const char *path, int flags, mode_t mode)
{
	return (int)seccomp::raw_syscall(__NR_openat, AT_FDCWD,
					 (intptr_t)path, flags, (intptr_t)mode,
					 0, 0);
}

int raw_fstatat(const char *path, struct stat *st)
{
	return (int)seccomp::raw_syscall(__NR_newfstatat, AT_FDCWD,
					 (intptr_t)path, (intptr_t)st, 0, 0, 0);
}

bool unescape_proc_path(std::string_view path, fixed_path &out) noexcept
{
	size_t w = 0;
	auto oct = [](char c) { return c >= '0' && c <= '7'; };
	for (size_t i = 0; i < path.size(); i++) {
		if (w + 1 >= out.buf.size())
			return false;
		if (path[i] == '\\' && i + 3 < path.size() &&
		    oct(path[i + 1]) && oct(path[i + 2]) && oct(path[i + 3])) {
			out.buf[w++] = (char)((path[i + 1] - '0') * 64 +
					      (path[i + 2] - '0') * 8 +
					      path[i + 3] - '0');
			i += 3;
		} else
			out.buf[w++] = path[i];
	}
	out.buf[out.len = w] = '\0';
	return true;
}

} // namespace

bool parse_map_files_path(const char *path, pid_t &pid,
			  unsigned long long &start,
			  unsigned long long &end)
{
	if (path == nullptr)
		return false;
	int consumed = 0;
	unsigned parsed_pid = 0;
	if (sscanf(path, "/proc/%u/map_files/%llx-%llx%n", &parsed_pid,
		   &start, &end, &consumed) != 3 ||
	    path[consumed] != '\0' || parsed_pid == 0 || start >= end)
		return false;
	pid = (pid_t)parsed_pid;
	return true;
}

bool is_map_files_path(const char *path)
{
	pid_t pid;
	unsigned long long start, end;
	return parse_map_files_path(path, pid, start, end);
}

namespace detail
{
std::optional<std::string_view>
select_accessible_path(std::string_view logical_path,
		       std::string_view proc_root_path, int root_stat_rc,
		       const struct stat *root_st, int logical_stat_rc,
		       const struct stat *logical_st,
		       unsigned long long maps_inode, dev_t maps_dev)
{
	auto matches = [&](const struct stat &st) {
		return maps_inode ? st.st_ino == (ino_t)maps_inode
				  : st.st_dev == maps_dev;
	};
	// Accessible /proc/<pid>/root view; overlayfs/nydus may report a
	// different st_dev than /proc/<pid>/maps, so non-zero inode wins.
	if (root_stat_rc == 0 && root_st && matches(*root_st))
		return proc_root_path;
	// On ptrace denial fall back to logical_path in the same mount ns.
	if ((root_stat_rc == -EACCES || root_stat_rc == -EPERM) &&
	    logical_stat_rc == 0 && logical_st && matches(*logical_st))
		return logical_path;
	return {};
}
} // namespace detail

std::optional<mapped_file_resolution>
resolve_map_files_path(const char *path)
{
	pid_t pid;
	unsigned long long wanted_start, wanted_end;
	if (!parse_map_files_path(path, pid, wanted_start, wanted_end))
		return {};

	std::array<char, 64> maps_path;
	snprintf(maps_path.data(), maps_path.size(), "/proc/%d/maps", (int)pid);
	int maps_fd = raw_openat(maps_path.data(), O_RDONLY | O_CLOEXEC, 0);
	if (maps_fd < 0)
		return {};

	std::array<char, 8192> buf;
	size_t pos = 0, end = 0;
	unsigned long long start, map_end, inode = 0;
	unsigned dev_major = 0, dev_minor = 0;
	bool eof = false, drop = false;
	std::string_view matched;
	for (;;) {
		char *nl = (char *)memchr(buf.data() + pos, '\n', end - pos);
		if (!nl && !eof) {
			end -= pos;
			if (end == buf.size() - 1) {
				drop = true;
				end = 0;
			} else if (end && pos)
				memmove(buf.data(), buf.data() + pos, end);
			pos = 0;
			int64_t n = seccomp::raw_syscall(
				__NR_read, maps_fd,
				(intptr_t)(buf.data() + end),
				(intptr_t)(buf.size() - 1 - end), 0, 0, 0);
			if (n > 0)
				end += (size_t)n;
			else if (n == 0)
				eof = true;
			else if (n != -EINTR)
				break;
			continue;
		}
		if (pos == end)
			break;
		char *line = buf.data() + pos;
		size_t line_len = nl ? (size_t)(nl - line) : (end - pos);
		line[line_len] = '\0';
		pos += line_len + (nl != nullptr);
		if (drop) {
			drop = !nl;
			continue;
		}
		int path_offset = 0;
		if (sscanf(line, "%llx-%llx %*4s %*x %x:%x %llu %n", &start,
			   &map_end, &dev_major, &dev_minor, &inode,
			   &path_offset) == 5 &&
		    start == wanted_start && map_end == wanted_end) {
			if (path_offset >= 0 && (size_t)path_offset < line_len)
				matched = { line + path_offset,
					    line_len - (size_t)path_offset };
			break;
		}
	}
	seccomp::raw_syscall(__NR_close, maps_fd, 0, 0, 0, 0, 0);
	while (!matched.empty() && matched.back() == '\r')
		matched.remove_suffix(1);
	if (matched.empty())
		return {};
	mapped_file_resolution res;
	if (!unescape_proc_path(matched, res.logical_path) ||
	    res.logical_path.buf[0] != '/' ||
	    std::string_view(res.logical_path).ends_with(" (deleted)"))
		return {};
	int n = snprintf(res.accessible_path.buf.data(),
			 res.accessible_path.buf.size(), "/proc/%d/root%.*s",
			 (int)pid, (int)res.logical_path.size(),
			 res.logical_path.data());
	if (n < 0 || (size_t)n >= res.accessible_path.buf.size())
		return {};
	res.accessible_path.len = (size_t)n;
	struct stat root_st = {}, logical_st = {};
	int root_rc = raw_fstatat(res.accessible_path.c_str(), &root_st);
	int logical_rc = (root_rc == -EACCES || root_rc == -EPERM)
				 ? raw_fstatat(res.logical_path.c_str(),
					       &logical_st)
				 : -1;
	auto accessible = detail::select_accessible_path(
		res.logical_path, res.accessible_path, root_rc, &root_st,
		logical_rc, logical_rc == 0 ? &logical_st : nullptr, inode,
		makedev(dev_major, dev_minor));
	if (!accessible)
		return {};
	if (accessible->data() == res.logical_path.data())
		res.accessible_path = res.logical_path;
	return res;
}

int open_map_files(const char *path, int oflag, mode_t mode)
{
	auto resolution = resolve_map_files_path(path);
	int rc = resolution
			 ? raw_openat(resolution->accessible_path.c_str(),
				      oflag, mode)
			 : -EACCES;
	if (rc < 0) {
		errno = -rc;
		return -1;
	}
	return rc;
}

FILE *fopen_map_files(const char *path, const char *flags)
{
	if (flags == nullptr) {
		errno = EINVAL;
		return nullptr;
	}
	bool update = strchr(flags, '+') != nullptr;
	int oflag = O_RDONLY;
	if (strchr(flags, 'w') != nullptr)
		oflag = (update ? O_RDWR : O_WRONLY) | O_CREAT | O_TRUNC;
	else if (strchr(flags, 'a') != nullptr)
		oflag = (update ? O_RDWR : O_WRONLY) | O_CREAT | O_APPEND;
	else if (update)
		oflag = O_RDWR;
	if (strchr(flags, 'e') != nullptr)
		oflag |= O_CLOEXEC;
	int fd = open_map_files(path, oflag, 0666);
	if (fd < 0)
		return nullptr;
	FILE *fp = fdopen(fd, flags);
	if (fp == nullptr)
		seccomp::raw_syscall(__NR_close, fd, 0, 0, 0, 0, 0);
	return fp;
}

} // namespace rootless
} // namespace bpftime

#else // Non-Linux builds keep linkable stubs; map_files is Linux-only.

namespace bpftime
{
namespace rootless
{

bool parse_map_files_path(const char *, pid_t &, unsigned long long &,
			  unsigned long long &)
{
	return false;
}

bool is_map_files_path(const char *)
{
	return false;
}

std::optional<mapped_file_resolution>
resolve_map_files_path(const char *)
{
	return {};
}

int open_map_files(const char *, int, mode_t)
{
	errno = ENOSYS;
	return -1;
}

FILE *fopen_map_files(const char *, const char *)
{
	errno = ENOSYS;
	return nullptr;
}

namespace detail
{
std::optional<std::string_view>
select_accessible_path(std::string_view, std::string_view, int,
		       const struct stat *, int, const struct stat *,
		       unsigned long long, dev_t)
{
	return {};
}
} // namespace detail

} // namespace rootless
} // namespace bpftime

#endif
