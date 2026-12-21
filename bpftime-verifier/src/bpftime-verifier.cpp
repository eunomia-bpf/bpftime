#include "asm_syntax.hpp"
#include "config.hpp"
#include "helpers.hpp"
#include <ebpf_base.h>
#include <linux/bpf.h>
#include <linux/bpf_common.h>
#include <linux/gpl/spec_type_descriptors.hpp>
#include <ostream>
#include <platform.hpp>
#include <cstring>
#include <ebpf_vm_isa.hpp>
#include <spec_type_descriptors.hpp>
#include <bpftime-verifier.hpp>
#include <crab_verifier.hpp>
#include <asm_unmarshal.hpp>
#include <exception>
#include <streambuf>
#include <variant>
#include <platform-impl.hpp>
static ebpf_verifier_options_t verifier_options = {
	.check_termination = true,
	.assume_assertions = false,
	.print_invariants = true,
	.print_failures = true,
	.no_simplify = true,
	.mock_map_fds = false,
	.strict = false,
	.print_line_info = true,
	.allow_division_by_zero = false,
	.setup_constraints = false,
};

namespace bpftime
{
namespace verifier
{
namespace {
class string_capture_streambuf final : public std::streambuf {
    public:
	explicit string_capture_streambuf(std::string &output) :
		output_(output)
	{
	}

    protected:
	std::streamsize xsputn(const char *s, std::streamsize count) override
	{
		output_.append(s, static_cast<size_t>(count));
		return count;
	}

	int_type overflow(int_type ch) override
	{
		if (!traits_type::eq_int_type(ch, traits_type::eof())) {
			output_.push_back(traits_type::to_char_type(ch));
		}
		return ch;
	}

    private:
	std::string &output_;
};
} // namespace

static std::optional<std::string>
verify_ebpf_program_impl(const uint64_t *raw_inst, size_t num_inst,
			 const std::string &section_name)
{
	raw_program prog;
	prog.filename = "BPFTIME_VERIFIER";
	prog.section = section_name;
	for (size_t i = 0; i < num_inst; i++) {
		ebpf_inst inst;
		static_assert(sizeof(inst) == sizeof(uint64_t), "");
		memcpy(&inst, &raw_inst[i], sizeof(inst));
		prog.prog.push_back(inst);
	}
	prog.info = {
		.platform = &bpftime_platform_spec,
		.map_descriptors = get_all_map_descriptors(),
		.type = bpftime_platform_spec.get_program_type(section_name,
							       ""),
	};
	global_program_info = prog.info;
	std::vector<std::vector<std::string> > notes;
	auto unmarshal_result = unmarshal(prog, notes);
	if (const auto *err = std::get_if<std::string>(&unmarshal_result)) {
		return *err;
	}
	const auto *inst_seq = std::get_if<InstructionSeq>(&unmarshal_result);
	if (!inst_seq) {
		return std::string("Unexpected unmarshal result");
	}
	ebpf_verifier_stats_t stats;
	stats.max_instruction_count = stats.total_unreachable =
		stats.total_warnings = 0;
	std::string verifier_message;
	string_capture_streambuf capture_buffer(verifier_message);
	std::ostream message_stream(&capture_buffer);
	auto result = ebpf_verify_program(message_stream, *inst_seq, prog.info,
					  &verifier_options, &stats);
	if (result) {
		return {};
	} else {
		return verifier_message;
	}
}

std::optional<std::string> verify_ebpf_program(const uint64_t *raw_inst,
					       size_t num_inst,
					       const std::string &section_name)
{
	// The platform callbacks throw for sections, helpers, map fds and map
	// types they cannot describe. Report that as a failed verification so
	// the caller applies its verifier mode instead of unwinding out of the
	// BPF_PROG_LOAD handler.
	try {
		return verify_ebpf_program_impl(raw_inst, num_inst,
						section_name);
	} catch (const std::exception &e) {
		return std::string("Verifier cannot check this program: ") +
		       e.what();
	}
}

void set_available_helpers(const std::vector<int32_t> &helpers)
{
	usable_helpers.clear();
	for (auto x : helpers)
		usable_helpers.insert(x);
}
void set_map_descriptors(const std::map<int, BpftimeMapDescriptor> &maps)
{
	// Prepare the replacement before changing the thread-local registry.
	decltype(map_descriptors) replacement;
	for (const auto &[k, v] : maps) {
		replacement[k] = EbpfMapDescriptor{
			.original_fd = v.original_fd,
			.type = v.type,
			.key_size = v.key_size,
			.value_size = v.value_size,
			.max_entries = v.max_entries,
			.inner_map_fd = v.inner_map_fd,
		};
	}
	map_descriptors.swap(replacement);
}

void set_non_kernel_helpers(
	const std::map<int32_t, BpftimeHelperProrotype> &protos)
{
	non_kernel_helpers.clear();
	for (const auto &[k, v] : protos) {
		non_kernel_helpers[k] = EbpfHelperPrototype{
			.name = v.name,
			.return_type = (ebpf_return_type_t)(int)v.return_type,
			.argument_type = {
				 (ebpf_argument_type_t)(int)v.argument_type[0],
				 (ebpf_argument_type_t)(int)v.argument_type[1],
				 (ebpf_argument_type_t)(int)v.argument_type[2],
				 (ebpf_argument_type_t)(int)v.argument_type[3],
				 (ebpf_argument_type_t)(int)v.argument_type[4],
			},
			.reallocate_packet = false,
			.context_descriptor = nullptr
		};
	}
}
std::map<int, BpftimeMapDescriptor> get_map_descriptors()
{
	std::map<int, BpftimeMapDescriptor> result;
	for (const auto &[k, v] : map_descriptors) {
		result[k] = { .original_fd = v.original_fd,
			      .type = v.type,
			      .key_size = v.key_size,
			      .value_size = v.value_size,
			      .max_entries = v.max_entries,
			      .inner_map_fd = v.inner_map_fd };
	}
	return result;
}
} // namespace verifier
} // namespace bpftime

// The platform registries are thread-local. Populate them on the calling
// thread with borrowed descriptors from the preload runtime.
extern "C" __attribute__((visibility("default"))) bool
bpftime_verify_program(const uint64_t *code, size_t n, const char *section,
		       const char *(*helper)(unsigned, size_t, int *),
		       bool (*map)(int, unsigned *),
		       void (*report)(const char *, size_t)) noexcept
{
	using namespace bpftime::verifier;
	try {
		std::vector<int32_t> ids;
		std::map<int32_t, BpftimeHelperProrotype> helpers;
		std::map<int, BpftimeMapDescriptor> maps;
		for (unsigned group = 1; group <= 3; ++group) {
			int id;
			for (size_t i = 0; auto name = helper(group, i, &id);
			     ++i) {
				ids.push_back(id);
				if (group != 3)
					continue;
				constexpr auto readable = bpftime::verifier::
					EBPF_ARGUMENT_TYPE_PTR_TO_READABLE_MEM_OR_NULL;
				auto &entry = helpers[id];
				entry = { name,
					  bpftime::verifier::
						  EBPF_RETURN_TYPE_INTEGER,
					  { readable } };
				if (id == 1000) {
					entry.argument_type
						[0] = bpftime::verifier::
						EBPF_ARGUMENT_TYPE_ANYTHING;
					entry.argument_type[1] = readable;
				}
			}
		}
		for (size_t i = 0; i < n; ++i) {
			ebpf_inst insn;
			memcpy(&insn, code + i, sizeof(insn));
			if (insn.opcode != 0x18 ||
			    (insn.src != 1 && insn.src != 2))
				continue;
			unsigned attr[4];
			if (map(insn.imm, attr))
				maps[insn.imm] = {
					insn.imm, attr[0], attr[1],
					attr[2],  attr[3], UINT32_MAX
				};
		}
		set_available_helpers(ids);
		set_non_kernel_helpers(helpers);
		set_map_descriptors(maps);
		if (auto error = verify_ebpf_program(code, n, section)) {
			report(error->data(), error->size());
			return false;
		}
		return true;
	} catch (...) {
		return false;
	}
}
