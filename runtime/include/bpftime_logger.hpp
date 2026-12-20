// SPDX-License-Identifier: MIT
#pragma once
#include "bpftime_runtime_rs.h"
#include <spdlog/common.h>
#include <utility>

namespace bpftime
{
// Format directly into a single record. No process logger or output device
// participates in runtime diagnostics, including before SHM is available.
template <spdlog::level::level_enum Level, typename... Args>
inline void log_record(spdlog::format_string_t<Args...> format,
		       Args &&...args) noexcept
{
	if constexpr (Level >= SPDLOG_ACTIVE_LEVEL) {
		char data[sizeof(LogRecord::data)];
		auto result = spdlog::fmt_lib::format_to_n(
			data, sizeof(data), format, std::forward<Args>(args)...);
		bpftime_log_emit(Level, data, result.out - data);
	}
}
} // namespace bpftime

#define BPFTIME_LOG_DEBUG ::bpftime::log_record<spdlog::level::debug>
#define BPFTIME_LOG_INFO ::bpftime::log_record<spdlog::level::info>
#define BPFTIME_LOG_WARN ::bpftime::log_record<spdlog::level::warn>
#define BPFTIME_LOG_ERROR ::bpftime::log_record<spdlog::level::err>
#define BPFTIME_LOG_CRITICAL ::bpftime::log_record<spdlog::level::critical>
