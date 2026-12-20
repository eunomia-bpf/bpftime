#pragma once
#include "bpftime_runtime_rs.h"
#include "spdlog/spdlog.h"
#include "spdlog/cfg/env.h"
#include "spdlog/sinks/base_sink.h"
#include "spdlog/sinks/stdout_color_sinks.h"
#include <atomic>
#include <string_view>
#include <thread>
#include <unistd.h>

namespace bpftime
{
struct log_sink final : spdlog::sinks::base_sink<spdlog::details::null_mutex> {
	char paths[3][4096]{};
	int fd;
	std::atomic<pid_t> writer{ 0 };
	pid_t process = getpid();
	explicit log_sink(std::string_view target) noexcept
		: fd(bpftime_log_open(target.data(), target.size(), paths,
				      sizeof(paths))) {}
	~log_sink() override
	{
		if (fd >= 0)
			close(fd);
	}
	void sink_it_(const spdlog::details::log_msg &msg) noexcept override
	{
		static thread_local std::atomic_flag active
#if defined(__linux__)
			__attribute__((tls_model("initial-exec")))
#endif
			{};
		if (active.test_and_set(std::memory_order_relaxed))
			return;

		// A child cannot wait for another thread from its parent.
		// Reopen the inherited file description so it has independent
		// file locks.
		const auto pid = getpid();
		auto owner = writer.load(std::memory_order_relaxed);
		while (owner == pid ||
		       !writer.compare_exchange_weak(
			       owner, pid, std::memory_order_acquire,
			       std::memory_order_relaxed)) {
			std::this_thread::yield();
			owner = writer.load(std::memory_order_relaxed);
		}
		if (process != pid) {
			process = pid;
			if (fd >= 0)
				close(fd);
			fd = -1;
		}
		spdlog::memory_buf_t buf;
		auto header = msg;
		header.payload = {};
		formatter_->format(header, buf);
		fd = bpftime_log_write(fd, paths, buf.data(),
				       buf.size() ? buf.size() - 1 : 0,
				       msg.payload.data(), msg.payload.size());
		writer.store(0, std::memory_order_release);
		active.clear(std::memory_order_relaxed);
	}
	void flush_() override {}
};

inline void bpftime_set_logger(std::string_view target) noexcept
{
	const bool console = target == "console";
	auto logger = std::make_shared<spdlog::logger>(
		console ? "stderr" : "bpftime_logger");
	if (console)
		logger->sinks().push_back(
			std::make_shared<spdlog::sinks::stderr_color_sink_mt>());
	else if (!target.empty()) {
		auto file = std::make_shared<log_sink>(target);
		if (file->fd >= 0)
			logger->sinks().push_back(file);
	}
	logger->set_error_handler([](const auto &) {});
	if (logger->sinks().empty())
		logger->set_level(spdlog::level::off);
	else {
		logger->set_pattern("[%Y-%m-%d %H:%M:%S][%^%l%$][%t] %v");
		logger->flush_on(spdlog::level::info);
	}
	spdlog::set_default_logger(logger);
	if (!logger->sinks().empty())
		spdlog::cfg::load_env_levels();
}

inline void bpftime_logger_flush() noexcept
{
	if (auto logger = spdlog::default_logger())
		logger->flush();
}
} // namespace bpftime
