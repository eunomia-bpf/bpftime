// SPDX-License-Identifier: MIT
#pragma once
#include "bpftime_runtime_rs.h"
#include "spdlog/spdlog.h"
#include "spdlog/cfg/env.h"
#include <string_view>

namespace bpftime
{
// Forward the borrowed payload immediately. Only the consumer renders
// diagnostic headers or touches a file descriptor.
inline void log_to_ring(const spdlog::details::log_msg &msg) noexcept
{
	bpftime_log_emit(msg.level, msg.payload.data(), msg.payload.size());
}

template <typename MakeOutput>
inline void bpftime_set_logger(std::string_view target,
			       MakeOutput make_output) noexcept
{
	auto logger =
		target.empty() ?
			std::make_shared<spdlog::logger>("bpftime_logger") :
			std::make_shared<spdlog::logger>(
				target == "console" ? "stderr" :
						      "bpftime_logger",
				make_output());
	logger->set_error_handler([](const auto &) {});
	if (target.empty())
		logger->set_level(spdlog::level::off);
	spdlog::set_default_logger(logger);
	if (!target.empty())
		spdlog::cfg::load_env_levels();
}
} // namespace bpftime
