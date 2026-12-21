#pragma once
#include <cstdint>
#include <string_view>
namespace bpftime::rootless {
// Stable synthetic tracepoint id; both tracefs mount aliases hash identically.
inline int32_t synthetic_tracepoint_id(std::string_view p) noexcept
{
	constexpr std::string_view dbg = "/sys/kernel/debug/tracing/events/";
	constexpr std::string_view trf = "/sys/kernel/tracing/events/";
	uint32_t h = 2166136261U; const auto feed = [&](std::string_view s) { for (unsigned char c : s) { h ^= c; h *= 16777619U; } };
	if (p.starts_with(dbg)) { feed(trf); p.remove_prefix(dbg.size()); } feed(p);
	return static_cast<int32_t>(1024U + h % 100000000U);
}
} // namespace bpftime::rootless
