#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>

namespace bpftime
{
// Two low bits are reserved for local view transitions.
inline uint64_t next_gpu_token()
{
	static std::atomic<uint64_t> seq{};
	auto now = std::chrono::steady_clock::now().time_since_epoch().count();
	return ((uint64_t(now) << 18) ^
		(seq.fetch_add(1, std::memory_order_relaxed) << 2)) | (1ULL << 63);
}
}
