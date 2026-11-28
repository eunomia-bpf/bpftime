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

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace bpftime
{

// Synthetic addresses of the binary-analysis thread-pointer functions;
// never dereferenced, only answered by system_analysis completion.
constexpr uint64_t SYNTHETIC_X86_FSBASE_WRITE_TASK_ADDR =
	0xffffffff81200700ULL;
constexpr uint64_t SYNTHETIC_ARM64_TLS_SET_ADDR = 0xffffffff81200800ULL;

// First address handed out by synthetic_kallsyms_from_real(). The high
// canonical-kernel range keeps every synthesized address unmappable from
// userspace, so an accidental direct access faults instead of reading
// unrelated memory. The two fixed slots above sit inside the same range.
constexpr uint64_t SYNTHETIC_KALLSYMS_FIRST_ADDR = 0xffffffff81010000ULL;

// Returns the synthetic /proc/kallsyms body. Entries follow the kernel
// format: "<hex address> <type> <name>\n". All addresses are nonzero text
// symbols so parsers that require at least one real address accept it.
//
// The set covers the symbols a generic eBPF tracer looks up during
// initialization (module boundaries and a handful of well-known functions).
// Unknown additional symbols simply fail lookup and are handled by callers.

// Rewrite the address column of a real /proc/kallsyms body. Names and types
// are preserved verbatim, so a tracer that resolves a kernel symbol by name
// (e.g. ebpfmanager looking up "__sys_connect" before falling back to a
// tracefs scan) finds every symbol the running kernel exports, while every
// address stays a nonzero value userspace cannot map. Each symbol gets a
// distinct address so address-to-symbol lookups cannot alias.
//
// The two addresses the system-analysis completion path matches by value keep
// their documented constants; everything else is laid out from
// SYNTHETIC_KALLSYMS_FIRST_ADDR in file order.
inline std::string synthetic_kallsyms_from_real(std::string_view real)
{
	std::string out;
	out.reserve(real.size() + real.size() / 8);
	uint64_t next = SYNTHETIC_KALLSYMS_FIRST_ADDR;
	size_t pos = 0;
	while (pos < real.size()) {
		size_t end = real.find('\n', pos);
		if (end == std::string_view::npos)
			end = real.size();
		std::string_view line = real.substr(pos, end - pos);
		pos = end + 1;
		const size_t first = line.find(' ');
		const size_t second = first == std::string_view::npos ?
					      std::string_view::npos :
					      line.find(' ', first + 1);
		if (first == std::string_view::npos ||
		    second == std::string_view::npos) {
			// Not "<address> <type> <name>": keep the line as it is.
			out.append(line);
			out.push_back('\n');
			continue;
		}
		const std::string_view name = line.substr(second + 1);
		const std::string_view bare =
			name.substr(0, name.find_first_of(" \t"));
		uint64_t address;
		if (bare == "x86_fsbase_write_task")
			address = SYNTHETIC_X86_FSBASE_WRITE_TASK_ADDR;
		else if (bare == "tls_set")
			address = SYNTHETIC_ARM64_TLS_SET_ADDR;
		else {
			address = next;
			next += 0x100;
			// Skip the two fixed slots so no other symbol aliases them.
			while (next == SYNTHETIC_X86_FSBASE_WRITE_TASK_ADDR ||
			    next == SYNTHETIC_ARM64_TLS_SET_ADDR)
				next += 0x100;
		}
		char digits[17];
		snprintf(digits, sizeof(digits), "%016llx",
			 static_cast<unsigned long long>(address));
		out.append(digits);
		out.push_back(' ');
		out.append(line.substr(first + 1, second - first - 1));
		out.push_back(' ');
		out.append(name);
		out.push_back('\n');
	}
	return out;
}

// Curated fallback used when the real /proc/kallsyms cannot be read at all.
// Addresses live in the same high range as the rewritten table.
inline const std::string &synthetic_kallsyms_content()
{
	// Addresses live in a high canonical-kernel-style range. They are
	// deliberately not real offsets of any running kernel.
	static const std::string content =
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
	return content;
}

// True for the one path the synthetic table can replace.
inline bool is_synthetic_kallsyms_path(const std::string &path)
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