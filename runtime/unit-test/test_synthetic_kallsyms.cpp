/* SPDX-License-Identifier: MIT
 *
 * Tests for the built-in synthetic /proc/kallsyms served in rootless mode.
 */
#include "catch2/catch_test_macros.hpp"

#if __linux__
#include "synthetic_kallsyms.hpp"
#include <string>
#include <set>

TEST_CASE("synthetic /proc/kallsyms table is parseable", "[syscall][kallsyms]")
{
	const std::string &content = bpftime::synthetic_kallsyms_content();
	REQUIRE_FALSE(content.empty());
	bool has_nonzero_text_symbol = false;
	bool has_stext = false;
	size_t lines = 0;
	size_t pos = 0;
	while (pos < content.size()) {
		size_t end = content.find('\n', pos);
		if (end == std::string::npos)
			end = content.size();
		std::string line = content.substr(pos, end - pos);
		if (!line.empty()) {
			lines++;
			// "<hex address> <type> <name>"
			size_t first = line.find(' ');
			REQUIRE(first != std::string::npos);
			REQUIRE(line.find(' ', first + 1) != std::string::npos);
			if (line.find(" T _stext") != std::string::npos)
				has_stext = true;
			if (line[0] != '0')
				has_nonzero_text_symbol = true;
		}
		pos = end + 1;
	}
	REQUIRE(lines >= 3);
	REQUIRE(has_stext);
	// A parser that requires at least one real address reads this as
	// "symbols are visible" instead of failing before loading a program.
	REQUIRE(has_nonzero_text_symbol);
}

TEST_CASE("synthetic table exposes symbols a generic tracer looks up",
	  "[syscall][kallsyms]")
{
	const std::string &content = bpftime::synthetic_kallsyms_content();
	for (const char *sym :
	     {"_stext", "_etext", "copy_from_user_nofault", "nmi_uaccess_okay",
	      "finish_task_switch"}) {
		REQUIRE(content.find(sym) != std::string::npos);
	}
}

TEST_CASE("a hidden real kallsyms keeps every symbol name", "[syscall][kallsyms]")
{
	// What kptr_restrict without CAP_SYSLOG serves in a rootless container.
	const std::string hidden =
		"0000000000000000 T _stext\n"
		"0000000000000000 T __sys_connect\n"
		"0000000000000000 t tcp_v4_destroy_sock\n"
		"0000000000000000 T x86_fsbase_write_task\n";
	const std::string rewritten =
		bpftime::synthetic_kallsyms_from_real(hidden);

	// Every name survives: a tracer that resolves a kernel symbol by name
	// (ebpfmanager looking up "__sys_connect" before scanning tracefs) must
	// find it here, or it falls back to a tracefs file a rootless container
	// does not have.
	for (const char *sym :
	     {"_stext", "__sys_connect", "tcp_v4_destroy_sock"})
		REQUIRE(rewritten.find(sym) != std::string::npos);

	// No address stays zero, so a parser that requires visible symbols
	// accepts the table.
	size_t pos = 0;
	size_t lines = 0;
	while (pos < rewritten.size()) {
		size_t end = rewritten.find('\n', pos);
		if (end == std::string::npos)
			end = rewritten.size();
		std::string line = rewritten.substr(pos, end - pos);
		pos = end + 1;
		REQUIRE(line.size() > 17);
		REQUIRE(line.substr(0, 16) != "0000000000000000");
		lines++;
	}
	REQUIRE(lines == 4);

	// The two addresses the system-analysis completion path matches by
	// value keep their documented constants.
	REQUIRE(rewritten.find("ffffffff81200700 T x86_fsbase_write_task") !=
		std::string::npos);
}

TEST_CASE("rewritten addresses are distinct", "[syscall][kallsyms]")
{
	// Aliasing two symbols onto one address makes an address-to-symbol
	// lookup return an unrelated name.
	std::string hidden = "0000000000000000 T x86_fsbase_write_task\n"
			     "0000000000000000 T tls_set\n";
	// Reach and cross both adjacent reserved slots in the ordinary sequence.
	for (size_t i = 0; i < 8000; ++i)
		hidden += "0000000000000000 T symbol_" + std::to_string(i) + "\n";
	const std::string rewritten =
		bpftime::synthetic_kallsyms_from_real(hidden);
	REQUIRE(rewritten.find("ffffffff81200800 T tls_set") !=
		std::string::npos);
	std::set<std::string> addresses;
	size_t pos = 0;
	while (pos < rewritten.size()) {
		size_t end = rewritten.find('\n', pos);
		REQUIRE(end != std::string::npos);
		REQUIRE(addresses.insert(rewritten.substr(pos, 16)).second);
		pos = end + 1;
	}
	REQUIRE(addresses.size() == 8002);
}

TEST_CASE("only /proc/kallsyms routes to the synthetic table",
	  "[syscall][kallsyms]")
{
	REQUIRE(bpftime::is_synthetic_kallsyms_path("/proc/kallsyms"));
	REQUIRE_FALSE(bpftime::is_synthetic_kallsyms_path("/proc/self/status"));
	REQUIRE_FALSE(
		bpftime::is_synthetic_kallsyms_path("/proc/kallsyms.bak"));
}

TEST_CASE("hidden addresses are detected from a kallsyms sample",
	  "[syscall][kallsyms]")
{
	// kptr_restrict without CAP_SYSLOG: every address is zero.
	const char *hidden = "0000000000000000 T _stext\n"
			     "0000000000000000 T _text\n"
			     "0000000000000000 t do_one_initcall\n";
	REQUIRE(bpftime::kallsyms_addresses_hidden(hidden));
	// A privileged kernel: real addresses must be served as they are.
	const char *visible = "ffffffff81000000 T _stext\n"
			      "ffffffff81000100 T _text\n";
	REQUIRE_FALSE(bpftime::kallsyms_addresses_hidden(visible));
	// One visible module address among hidden core symbols also counts.
	const char *mixed = "0000000000000000 T _stext\n"
			    "ffffffffc0123456 t nf_conntrack_in\t[livepatch]\n";
	REQUIRE_FALSE(bpftime::kallsyms_addresses_hidden(mixed));
}
#endif