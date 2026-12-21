// SPDX-License-Identifier: MIT
#pragma once
#include "ring_logger.hpp"
#include <bpftime_config.hpp>
#include <spdlog/sinks/callback_sink.h>
#include <atomic>

namespace bpftime::log_output
{
extern "C" {
extern std::atomic<bool> bpftime_log_enabled, bpftime_log_busy;
void bpftime_log_message(int, const char *, size_t) noexcept;
void bpftime_log_setup(const char *, int, bool) noexcept;
void bpftime_log_drain(bool = false) noexcept;
}

// Adapt the existing C++ logger's borrowed payload at the ABI boundary.
inline void setup(const char *target, bool standalone = false) noexcept
{
	if (!target || !*target)
		target = DEFAULT_LOGGER_OUTPUT_PATH;
	bpftime_set_logger(target, [] {
		return std::make_shared<spdlog::sinks::callback_sink_mt>(
			[](const spdlog::details::log_msg &msg) {
				bpftime_log_message(msg.level, msg.payload.data(),
						    msg.payload.size());
			});
	});
	bpftime_log_setup(target, spdlog::get_level(), standalone);
}
inline void setup_cli() noexcept
{
	setup(getenv("BPFTIME_LOG_OUTPUT"), true);
}
} // namespace bpftime::log_output
