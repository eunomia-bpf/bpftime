// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace bpftime
{

// Synthetic addresses of the binary-analysis thread-pointer functions;
// never dereferenced, only answered by system_analysis completion.
constexpr uint64_t SYNTHETIC_X86_FSBASE_WRITE_TASK_ADDR =
	0xffffffff81200700ULL;
constexpr uint64_t SYNTHETIC_ARM64_TLS_SET_ADDR = 0xffffffff81200800ULL;

// High kernel range for synthesized addresses, unmappable from userspace.
constexpr uint64_t SYNTHETIC_KALLSYMS_FIRST_ADDR = 0xffffffff81010000ULL;

extern "C" {
const char *bpftime_kallsyms_fallback(size_t *);
bool bpftime_kallsyms_hidden(const char *, size_t);
void bpftime_rewrite_kallsyms(char *, size_t, uint64_t *);
}
inline void rewrite_hidden_kallsyms(char *data, size_t n, uint64_t &next)
{
	bpftime_rewrite_kallsyms(data, n, &next);
}
inline std::string_view synthetic_kallsyms_fallback()
{
	size_t n;
	const char *data = bpftime_kallsyms_fallback(&n);
	return { data, n };
}
inline bool kallsyms_addresses_hidden(std::string_view s)
{
	return bpftime_kallsyms_hidden(s.data(), s.size());
}
extern "C" bool is_synthetic_kallsyms_path(const char *);
} // namespace bpftime
