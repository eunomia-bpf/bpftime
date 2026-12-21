// SPDX-License-Identifier: MIT
#pragma once
#include "syscall_context.hpp"
#include <filesystem>
#include <optional>
#include <string>

namespace bpftime
{
extern "C" {
int determine_uprobe_perf_type();
int determine_uprobe_retprobe_bit();
int determine_kprobe_perf_type();
int determine_kprobe_retprobe_bit();
int bpftime_start_up(void *, bool (*)(void *), void (*)());
bool bpftime_synthetic_content(const char *, char *);
bool bpftime_redirect(const char *, bool, char *);
bool bpftime_redirect_at(int, const char *, bool, char *);
}

inline std::optional<std::string>
get_synthetic_file_content(const std::filesystem::path &path)
{
	char out[4096]{};
	if (bpftime_synthetic_content(path.c_str(), out))
		return out;
	return {};
}
inline std::optional<std::string>
resolve_redirected_path(const std::filesystem::path &path, bool writable = false)
{
	char out[4096]{};
	if (bpftime_redirect(path.c_str(), writable, out))
		return out;
	return {};
}
constexpr uint64_t PERF_UPROBE_REF_CTR_OFFSET_SHIFT = 32;
} // namespace bpftime
