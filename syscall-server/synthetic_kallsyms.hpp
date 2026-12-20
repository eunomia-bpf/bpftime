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

// Overwrite the all-zero address column of a hidden /proc/kallsyms in place,
// assigning distinct nonzero synthetic addresses and keeping the fixed slots.
inline void rewrite_hidden_kallsyms(char *data, size_t size,
				    uint64_t &next) noexcept
{
	static constexpr char kHex[] = "0123456789abcdef";
	for (size_t pos = 0; pos < size;) {
		std::string_view line(data + pos, size - pos);
		size_t nl = line.find('\n');
		if (nl == std::string_view::npos)
			nl = line.size();
		line = line.substr(0, nl);
		size_t sp1 = line.find(' ');
		size_t sp2 = sp1 == std::string_view::npos ?
			     std::string_view::npos :
			     line.find(' ', sp1 + 1);
		if (sp1 == 16 && sp2 != std::string_view::npos) {
			auto name = line.substr(sp2 + 1);
			name = name.substr(0, name.find_first_of(" \t"));
			uint64_t addr = next;
			if (name == "x86_fsbase_write_task")
				addr = SYNTHETIC_X86_FSBASE_WRITE_TASK_ADDR;
			else if (name == "tls_set")
				addr = SYNTHETIC_ARM64_TLS_SET_ADDR;
			else
				do {
					next += 0x100;
				} while (
					next == SYNTHETIC_X86_FSBASE_WRITE_TASK_ADDR ||
					next == SYNTHETIC_ARM64_TLS_SET_ADDR);
			for (int i = 15; i >= 0; --i, addr >>= 4)
				data[pos + i] = kHex[addr & 0xfu];
		}
		pos += nl + 1;
	}
}

// Returns the curated fallback /proc/kallsyms body. Entries follow the kernel
// format: "<hex address> <type> <name>\n". All addresses are nonzero text
// symbols so parsers that require at least one real address accept it.
//
// The set covers the symbols a generic eBPF tracer looks up during
// initialization (module boundaries and a handful of well-known functions).
// Unknown additional symbols simply fail lookup and are handled by callers.
inline constexpr std::string_view synthetic_kallsyms_fallback() noexcept
{
	// Addresses live in a high canonical-kernel-style range. They are
	// deliberately not real offsets of any running kernel.
	return
		"ffffffff81000000 T _stext\n"
		"ffffffff81000100 T _text\n"
		"ffffffff81001000 T startup_64\n"
		"ffffffff81200000 T copy_from_user_nofault\n"
		"ffffffff81200100 T nmi_uaccess_okay\n"
		"ffffffff81200200 T finish_task_switch\n"
		"ffffffff81200300 T __schedule\n"
		"ffffffff81200400 T sched_switch\n"
		"ffffffff81200500 T __x64_sys_getpid\n"
		"ffffffff81200600 T prctl_set_seccomp\n"
		"ffffffff81200700 T x86_fsbase_write_task\n"
		"ffffffff81200800 T tls_set\n"
		"ffffffff82000000 T _etext\n";
}

// True for the one path the synthetic table can replace.
inline bool is_synthetic_kallsyms_path(std::string_view path) noexcept
{
	return path == "/proc/kallsyms";
}

// True when a sample of /proc/kallsyms carries no nonzero address, which is
// what kptr_restrict without CAP_SYSLOG produces in an unprivileged
// container. A privileged kernel reports real addresses, and then the real
// file has to be served: fabricated addresses would make every
// address-to-symbol lookup in the traced process wrong, and their static
// offsets do not even match the running kernel.
inline bool kallsyms_addresses_hidden(std::string_view sample)
{
	size_t pos = 0;
	while (pos < sample.size()) {
		size_t end = sample.find('\n', pos);
		if (end == std::string_view::npos)
			end = sample.size();
		std::string_view line = sample.substr(pos, end - pos);
		pos = end + 1;
		size_t space = line.find(' ');
		if (space == std::string_view::npos || space == 0)
			continue;
		for (char ch : line.substr(0, space)) {
			if (ch != '0')
				return false;
		}
	}
	return true;
}

} // namespace bpftime

#endif // BPFTIME_SYNTHETIC_KALLSYMS_H