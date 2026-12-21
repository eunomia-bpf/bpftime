// SPDX-License-Identifier: MIT
#pragma once
#include <spdlog/sinks/callback_sink.h>
#include "spdlog/spdlog.h"
#include "spdlog/cfg/env.h"
#include <cstdlib>
#include <string_view>

namespace bpftime
{
template <typename Sink, typename Callback>
inline void bpftime_set_logger(std::string_view target,
			       Callback callback) noexcept
{
	auto logger = std::make_shared<spdlog::logger>(
		target == "console" ? "stderr" : "bpftime_logger");
	logger->set_error_handler([](const auto &) {});
	if (target.empty())
		logger->set_level(spdlog::level::off);
	else
		logger->sinks().push_back(std::make_shared<Sink>(callback));
	spdlog::set_default_logger(logger);
	if (!target.empty()) {
		const char *level = std::getenv("SPDLOG_LEVEL");
		if (level && *level)
			spdlog::cfg::load_env_levels();
		else
			spdlog::cfg::load_env_levels("BPFTIME_LOG_LEVEL");
	}
}
} // namespace bpftime
