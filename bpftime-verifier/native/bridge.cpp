#include "asm_unmarshal.hpp"
#include "crab_verifier.hpp"
#include <cstring>
#include <sstream>

extern "C" {
bool bpftime_helper_allowed(int);
const char *bpftime_helper_proto(int, ebpf_return_type_t *, ebpf_argument_type_t *);
bool bpftime_map_supported(unsigned);
bool bpftime_verifier_error(void *, const char *, size_t);
}

static const auto platform = [] {
	auto api = g_ebpf_platform_linux;
	api.is_helper_usable = bpftime_helper_allowed;
	api.get_helper_prototype = [](int id) {
		EbpfHelperPrototype p{};
		p.name = bpftime_helper_proto(id, &p.return_type, p.argument_type);
		return p.name ? p : g_ebpf_platform_linux.get_helper_prototype(id);
	};
	api.get_map_descriptor = [](int fd) -> EbpfMapDescriptor & {
		if (auto *map = find_map_descriptor(fd))
			return *map;
		throw std::runtime_error("Invalid map fd: " + std::to_string(fd));
	};
	api.get_map_type = [](unsigned type) {
		if (!bpftime_map_supported(type))
			throw std::runtime_error("Unsupported map type by bpftime: " + std::to_string(type));
		return g_ebpf_platform_linux.get_map_type(type);
	};
	return api;
}();

extern "C" bool bpftime_prevail(const uint64_t *code, size_t n, const char *section,
				const EbpfMapDescriptor *maps, size_t count,
				const ebpf_verifier_options_t *options, void *error) noexcept
try {
	// Use the native layout for bpftime's policy. Omitted flags are false.
	static constexpr ebpf_verifier_options_t policy{
		.check_termination = true,
		.print_invariants = true,
		.print_failures = true,
		.no_simplify = true,
		.print_line_info = true,
	};
	if (!options)
		options = &policy;
	static_assert(sizeof(ebpf_inst) == sizeof(uint64_t));
	raw_program prog;
	prog.section = section;
	prog.prog.resize(n);
	std::memcpy(prog.prog.data(), code, n * sizeof(ebpf_inst));
	prog.info.platform = &platform;
	if (count)
		prog.info.map_descriptors.assign(maps, maps + count);
	prog.info.type = platform.get_program_type(section, "");
	auto result = unmarshal(prog);
	if (auto *err = std::get_if<std::string>(&result))
		return bpftime_verifier_error(error, err->data(), err->size());
	std::ostringstream out;
	if (ebpf_verify_program(out, std::get<InstructionSeq>(result), prog.info, options, nullptr))
		return true;
	auto msg = std::move(out).str();
	return bpftime_verifier_error(error, msg.data(), msg.size());
} catch (const std::exception &e) {
	return bpftime_verifier_error(error, e.what(), std::strlen(e.what()));
} catch (...) {
	return false;
}
