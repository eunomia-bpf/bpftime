/* SPDX-License-Identifier: MIT
 *
 * Built-in synthetic /proc/kallsyms content for rootless operation.
 *
 * In an unprivileged container the kernel hides symbol addresses:
 * /proc/kallsyms reports every address as zero, which makes strict parsers
 * (e.g. the OpenTelemetry eBPF profiler's NewSymbolizer) fail with an
 * ErrSymbolPermissions-style error before any eBPF program is loaded.
 *
 * The real kernel addresses are never dereferenced under bpftime:
 *  - bpf_get_current_task() returns a synthetic per-thread task buffer,
 *  - system-analysis programs are completed from map values instead of
 *    reading kernel memory, and
 *  - bpf_probe_read_kernel() on an unreachable address fails with -EFAULT
 *    rather than leaking kernel memory.
 *
 * Providing a stable, well-formed table therefore lets an unmodified
 * userspace profiler initialize without a real System.map, while keeping
 * every address inside a non-canonical/high range that userspace cannot
 * map, so an accidental direct access faults safely.
 */
#ifndef BPFTIME_SYNTHETIC_KALLSYMS_H
#define BPFTIME_SYNTHETIC_KALLSYMS_H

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
inline bool is_synthetic_kallsyms_path(std::string_view path) noexcept
{
	return path == "/proc/kallsyms";
}
} // namespace bpftime
#endif
