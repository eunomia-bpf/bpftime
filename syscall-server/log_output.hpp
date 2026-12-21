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
#include <poll.h>
#include <sys/socket.h>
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
enum class sink { direct, regular_stderr, pipe, terminal, socket };
inline sink output;
inline bool standalone;

inline void close_log() noexcept
{
#ifdef __linux__
	raw_syscall(SYS_close, fd);
#else
	close_file(fd);
#endif
	fd = -1;
}

// Rotation runs on the intercepted thread. Keep even failed opens and
// inode checks off libc's errno path.
inline bool open_log() noexcept
{
	constexpr int flags = O_WRONLY | O_CREAT | O_APPEND | O_NONBLOCK |
			      O_NOFOLLOW | O_CLOEXEC;
	struct stat file, current;
#ifdef __linux__
	fd = raw_syscall(SYS_openat, AT_FDCWD, intptr_t(path), flags, 0666);
	if (fd < 0)
		return false;
	const bool valid =
		!raw_syscall(SYS_flock, fd, LOCK_EX | LOCK_NB) &&
		!raw_syscall(SYS_fstat, fd, intptr_t(&file)) &&
		S_ISREG(file.st_mode) &&
		!raw_syscall(SYS_newfstatat, AT_FDCWD, intptr_t(path),
			     intptr_t(&current), AT_SYMLINK_NOFOLLOW);
#else
	fd = open_file(path, flags, 0666);
	if (fd < 0)
		return false;
	const bool valid = !flock(fd, LOCK_EX | LOCK_NB) && !fstat(fd, &file) &&
			   S_ISREG(file.st_mode) && !lstat(path, &current);
#endif
	if (!valid || file.st_ino != current.st_ino || file.st_dev != current.st_dev) {
		close_log();
		return false;
	}
	remaining = size_t(file.st_size) < cap ? cap - file.st_size : 0;
	return true;
}

#ifdef __linux__
inline bool writable(int target) noexcept
{
	pollfd pfd{ target, POLLOUT, 0 };
	timespec zero{};
	return raw_syscall(SYS_ppoll, intptr_t(&pfd), 1, intptr_t(&zero),
			   0, 0) == 1 &&
	       (pfd.revents & POLLOUT) &&
	       !(pfd.revents & (POLLERR | POLLHUP | POLLNVAL));
}

inline ssize_t write_line(const char *line, size_t n) noexcept
{
	if (output == sink::socket)
		return raw_syscall(SYS_sendto, fd, intptr_t(line), n,
				   MSG_NOSIGNAL | MSG_DONTWAIT, 0, 0);
	if ((output == sink::pipe || output == sink::terminal) && !writable(fd))
		return -EAGAIN;
	return raw_syscall(SYS_write, fd, intptr_t(line), n);
}
#endif

inline bool rotate_log() noexcept
{
#ifdef __linux__
	auto move = [](const char *from, const char *to) {
#ifdef SYS_renameat
		return raw_syscall(SYS_renameat, AT_FDCWD, intptr_t(from),
				   AT_FDCWD, intptr_t(to));
#else
		return raw_syscall(SYS_renameat2, AT_FDCWD, intptr_t(from),
				   AT_FDCWD, intptr_t(to), 0);
#endif
	};
	const auto rc = move(first, second);
	return (rc == 0 || rc == -ENOENT) && move(path, first) == 0;
#else
	return (rename(first, second) == 0 || errno == ENOENT) &&
	       rename(path, first) == 0;
#endif
}

inline bool emit(int32_t level, const void *data, size_t len) noexcept
{
	if (!enabled.load() || level >= spdlog::level::off)
		return true;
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
		const bool rotated = rotate_log();
		close_log();
		if (!rotated || !open_log() || n > remaining) {
			enabled.store(false);
			return false;
		}
	}
#ifdef __linux__
	auto written = write_line(line, n);
	if (!path[0] && (written == -EAGAIN || written == -EINTR))
		return false;
#else
	auto written = ::write(fd, line, n);
#endif
	if (written < 0 || (path[0] && written != ssize_t(n))) {
		enabled.store(false);
		if (path[0])
			close_log();
	} else if (path[0]) {
		remaining -= n;
	}
	return written == ssize_t(n);
}

// Startup messages share the first batch with records from the ring.
inline std::atomic<bool> busy{ false };
inline LogRecord batch[64];
inline size_t startup_count;
inline void log_server_message(const spdlog::details::log_msg &msg) noexcept
{
	if (bpftime_global_shm_is_initialized()) {
		log_to_ring(msg);
		return;
	}
	if (!enabled.load() || busy.exchange(true, std::memory_order_acquire))
		return;
	if (standalone) {
		emit(msg.level, msg.payload.data(), msg.payload.size());
	} else if (startup_count < std::size(batch)) {
		auto &record = batch[startup_count++];
		record.level = msg.level;
		record.len = std::min(msg.payload.size(), sizeof(record.data));
		memcpy(record.data, msg.payload.data(), record.len);
	}
	busy.store(false, std::memory_order_release);
}

inline int minimum_level;

inline void flush_batch(size_t count) noexcept
{
#ifdef __linux__
	// Open only for this batch. Keeping a private descriptor across host
	// calls would let a later dup2 replace it with a blocking writer.
	const bool pipe = output == sink::pipe;
	const bool stream = pipe || output == sink::terminal;
	const bool private_fd = stream || output == sink::regular_stderr;
	if (private_fd) {
		// Check for a real reader before opening the pipe. Hold a read
		// reference for this batch so a disconnect after ppoll cannot
		// raise SIGPIPE. Never read from it or change stderr's flags.
		if (pipe && !writable(STDERR_FILENO))
			return;
		fd = stream ?
			raw_syscall(SYS_openat, AT_FDCWD, intptr_t("/proc/self/fd/2"),
				    (pipe ? O_RDWR : O_WRONLY) | O_NONBLOCK |
					    O_CLOEXEC | O_NOCTTY) :
			raw_syscall(SYS_fcntl, STDERR_FILENO, F_DUPFD_CLOEXEC, 3);
		if (fd < 0)
			return;
		// stderr may have been redirected since setup.
		struct stat st;
		if (raw_syscall(SYS_fstat, fd, intptr_t(&st)) ||
		    (pipe && !S_ISFIFO(st.st_mode)) ||
		    (output == sink::terminal && !S_ISCHR(st.st_mode)) ||
		    (!stream && !S_ISREG(st.st_mode))) {
			raw_syscall(SYS_close, fd);
			return;
		}
	}
#endif
	for (size_t i = 0; i < count; ++i) {
		const auto &record = batch[i];
		if ((record.level < 0 || record.level >= minimum_level) &&
		    !emit(record.level, record.data, record.len))
			break;
	}
#ifdef __linux__
	if (private_fd)
		raw_syscall(SYS_close, fd);
#endif
}

inline void drain(bool final = false) noexcept
{
	if (!enabled.load() || busy.exchange(true, std::memory_order_acquire))
		return;

	// Each ring slot holds a publication tag and one record. At exit
	// allow a full ring in addition to any staged startup messages,
	// without following concurrent producers indefinitely.
	constexpr size_t slot = sizeof(uint64_t) + sizeof(LogRecord);
	size_t left = sizeof(LogRing::data) / slot;
	do {
		const auto staged = startup_count;
		startup_count = 0;
		const auto n = bpftime_shm_log_ring_drain(
			batch + staged, std::min(left, std::size(batch) - staged));
		if (!staged && !n)
			break;
		flush_batch(staged + n);
		left -= n;
	} while (final && left && enabled.load());
	busy.store(false, std::memory_order_release);
}

inline void setup(const char *target = getenv("BPFTIME_LOG_OUTPUT"),
		  decltype(open_file) opener = ::open,
		  decltype(close_file) closer = ::close) noexcept
{
	enabled.store(false);
	if (fd >= 0 && path[0])
		close_log();
	fd = -1;
	startup_count = 0;
	output = sink::direct;
	open_file = opener;
	close_file = closer;
	if (!target || !*target)
		target = DEFAULT_LOGGER_OUTPUT_PATH;
	bpftime_set_logger(target, [] {
		return std::make_shared<spdlog::sinks::callback_sink_mt>(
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
#ifdef __linux__
				raw_syscall(SYS_mkdirat, AT_FDCWD, intptr_t(path), 0755);
#else
				mkdir(path, 0755);
#endif
				*p = '/';
			}
		}
		if (!open_log())
			return;
	} else {
		fd = STDERR_FILENO;
#ifdef __linux__
		if (!standalone) {
			struct stat st;
			if (raw_syscall(SYS_fstat, fd, intptr_t(&st)))
				return;
			if (S_ISSOCK(st.st_mode))
				output = sink::socket;
			else if (S_ISFIFO(st.st_mode))
				output = sink::pipe;
			else if (S_ISCHR(st.st_mode) && isatty(fd))
				output = sink::terminal;
			else if (S_ISREG(st.st_mode))
				output = sink::regular_stderr;
			else
				return;
		}
#endif
	}
	enabled.store(true);
}

inline void setup_cli() noexcept
{
	standalone = true;
	setup();
	if (enabled.load())
		std::atexit([] { drain(true); });
}
} // namespace bpftime::log_output
