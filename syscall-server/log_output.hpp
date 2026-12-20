// SPDX-License-Identifier: MIT
#pragma once
#include "ring_logger.hpp"
#include <spdlog/sinks/callback_sink.h>
#include <bpftime_config.hpp>
#include <bpftime_shm.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#ifdef __linux__
#include "raw_syscall.hpp"
#include <sys/syscall.h>
#endif
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iterator>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace bpftime::log_output
{
inline char path[4096], first[4096], second[4096];
inline std::atomic<bool> enabled;
inline int (*open_file)(const char *, int, ...);
inline int (*close_file)(int);
constexpr size_t cap = 5 << 20;

inline int fd = -1;
inline size_t remaining;

// Hold the nonblocking lock for this file generation. Only opening or
// rotating a file needs to inspect its size and identity.
inline bool open_log() noexcept
{
	fd = open_file(path, O_WRONLY | O_CREAT | O_APPEND | O_NONBLOCK |
				     O_NOFOLLOW | O_CLOEXEC, 0666);
	if (fd < 0)
		return false;
	struct stat file, current;
	if (flock(fd, LOCK_EX | LOCK_NB) || fstat(fd, &file) ||
	    !S_ISREG(file.st_mode) || lstat(path, &current) ||
	    file.st_ino != current.st_ino || file.st_dev != current.st_dev) {
		close_file(fd);
		fd = -1;
		return false;
	}
	remaining = size_t(file.st_size) < cap ? cap - file.st_size : 0;
	return true;
}

inline void emit(int32_t level, const void *data, size_t len) noexcept
{
	if (!enabled.load() || level >= spdlog::level::off)
		return;
	char line[sizeof(LogRecord::data) + 32];
	size_t n = 0;
	if (level >= 0) {
		auto name = spdlog::level::to_string_view(
			static_cast<spdlog::level::level_enum>(level));
		line[n++] = '[';
		memcpy(line + n, name.data(), name.size());
		n += name.size();
		line[n++] = ']';
		line[n++] = ' ';
	}
	len = std::min(len, sizeof(LogRecord::data));
	memcpy(line + n, data, len);
	n += len;
	if (level >= 0)
		line[n++] = '\n';
	if (path[0] && n > remaining) {
		bool rotated = (rename(first, second) == 0 || errno == ENOENT) &&
			       rename(path, first) == 0;
		close_file(fd);
		fd = -1;
		if (!rotated || !open_log() || n > remaining) {
			enabled.store(false);
			return;
		}
	}
#ifdef __linux__
	auto written = raw_syscall(SYS_write, fd, intptr_t(line), n);
#else
	auto written = ::write(fd, line, n);
#endif
	if (written != ssize_t(n)) {
		enabled.store(false);
		if (path[0]) {
			close_file(fd);
			fd = -1;
		}
	} else if (path[0]) {
		remaining -= n;
	}
}

// Before SHM exists, reuse the first drain batch for server console
// messages. Only the signal-blocked worker may write to a host pipe.
inline LogRecord batch[64];
inline size_t startup_count;
inline bool standalone;
inline void log_server_message(const spdlog::details::log_msg &msg) noexcept
{
	if (bpftime_global_shm_is_initialized()) {
		log_to_ring(msg);
	} else if (standalone || path[0]) {
		emit(msg.level, msg.payload.data(), msg.payload.size());
	} else if (enabled.load() && startup_count < std::size(batch)) {
		auto &record = batch[startup_count++];
		record.level = msg.level;
		record.len = std::min(msg.payload.size(), sizeof(record.data));
		memcpy(record.data, msg.payload.data(), record.len);
	}
}

inline int minimum_level;

inline void drain() noexcept
{
	if (!enabled.load())
		return;
	auto count = startup_count;
	startup_count = 0;
	count += bpftime_shm_log_ring_drain(batch + count, std::size(batch) - count);
	for (size_t i = 0; i < count; ++i) {
		const auto &record = batch[i];
		if (record.level < 0 || record.level >= minimum_level)
			emit(record.level, record.data, record.len);
	}
}

inline void setup(const char *target = getenv("BPFTIME_LOG_OUTPUT"),
		  decltype(open_file) opener = ::open,
		  decltype(close_file) closer = ::close) noexcept
{
	enabled.store(false);
	if (fd >= 0 && path[0])
		close_file(fd);
	fd = -1;
	open_file = opener;
	close_file = closer;
	if (!target || !*target)
		target = DEFAULT_LOGGER_OUTPUT_PATH;
	bpftime_set_logger(target, [] {
		return std::make_shared<spdlog::sinks::callback_sink_st>(
			log_server_message);
	});
	minimum_level = spdlog::get_level();
	if (!*target)
		return;
	path[0] = 0;
	if (strcmp(target, "console")) {
		const char *home = "";
		if (target[0] == '~') {
			home = getenv("HOME");
			if (!home || !*home || target[1] != '/')
				return;
			++target;
		}
		if (strlen(home) + strlen(target) > sizeof(path) - 3)
			return;
		strcpy(path, home);
		strcat(path, target);
		strcpy(first, path);
		strcat(first, ".1");
		strcpy(second, path);
		strcat(second, ".2");
		for (char *p = path + 1; *p; ++p) {
			if (*p == '/') {
				*p = 0;
				mkdir(path, 0755);
				*p = '/';
			}
		}
		if (!open_log())
			return;
	} else {
		fd = STDERR_FILENO;
	}
	enabled.store(true);
}

inline void setup_cli() noexcept
{
	standalone = true;
	setup();
	if (enabled.load())
		std::atexit(drain);
}
} // namespace bpftime::log_output
