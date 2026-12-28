#include "asm_unmarshal.hpp"
#include "crab_verifier.hpp"
#include <cstring>
#include <set>
#include <sstream>

extern "C" {
bool bpftime_helper_allowed(int);
const char *bpftime_helper_proto(int, ebpf_return_type_t *, ebpf_argument_type_t *);
}

static constexpr ebpf_platform_t platform{
	.get_helper_prototype = [](int id) {
		EbpfHelperPrototype p{};
		p.name = bpftime_helper_proto(id, &p.return_type, p.argument_type);
		return p.name ? p : g_ebpf_platform_linux.get_helper_prototype(id);
	},
	.is_helper_usable = bpftime_helper_allowed,
	.get_map_descriptor = [](int fd) -> EbpfMapDescriptor & {
		auto *map = find_map_descriptor(fd);
		return map ? *map : throw std::runtime_error("Invalid map fd: " + std::to_string(fd));
	},
	.get_map_type = [](unsigned type) {
		if (type != 1 && type != 2 && type != 27) // hash, array, ring buffer
			throw std::runtime_error("Unsupported map type by bpftime: " + std::to_string(type));
		return g_ebpf_platform_linux.get_map_type(type);
	},
};

static const char *fail(std::string_view msg) noexcept
try {
	static thread_local std::string last_error;
	return msg.empty() ? "" : (last_error = msg).c_str();
} catch (...) {
	return "";
}

extern "C" const char *bpftime_prevail(const uint8_t *code, size_t n, const char *section,
				       const EbpfMapDescriptor *maps, size_t count,
				       bool (*lookup)(int, uint32_t (*)[4])) noexcept
try {
	// Use the native layout for bpftime's policy. Omitted flags are false.
	static constexpr ebpf_verifier_options_t policy{
		.check_termination = true,
		.print_invariants = true,
		.print_failures = true,
		.no_simplify = true,
		.print_line_info = true,
	};
	static_assert(sizeof(ebpf_inst) == sizeof(uint64_t));
	raw_program prog{.prog = std::vector<ebpf_inst>(n)};
	std::memcpy(prog.prog.data(), code, n * sizeof(ebpf_inst));
	prog.info = {.platform = &platform, .type = g_ebpf_platform_linux.get_program_type(section, "")};
	if (!lookup && count)
		prog.info.map_descriptors.assign(maps, maps + count);
	auto result = unmarshal(prog);
	if (auto *err = std::get_if<std::string>(&result))
		return fail(*err);
	const auto &insns = std::get<InstructionSeq>(result);
	if (lookup) {
		// Resolve each decoded map once, never an immediate payload word.
		std::set<int> fds;
		for (const auto &[label, insn, line] : insns) {
			auto *load = std::get_if<LoadMapFd>(&insn);
			uint32_t attr[4];
			if (load && fds.insert(load->mapfd).second && lookup(load->mapfd, &attr))
				prog.info.map_descriptors.push_back({load->mapfd, attr[0], attr[1], attr[2], attr[3], DEFAULT_MAP_FD});
		}
	}
	std::ostringstream out;
	return ebpf_verify_program(out, insns, prog.info, &policy, nullptr) ? nullptr : fail(out.view());
} catch (const std::exception &e) {
	return fail(e.what());
} catch (...) {
	return "";
}
