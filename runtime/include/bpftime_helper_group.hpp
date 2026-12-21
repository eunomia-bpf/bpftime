#ifndef _BPFTIME_HELPER_GROUP_HPP
#define _BPFTIME_HELPER_GROUP_HPP
#include <cinttypes>
#include <span>
#include <type_traits>
#include <vector>
#include "base_attach_impl.hpp"
#include "bpftime_prog.hpp"

#ifdef ENABLE_BPFTIME_VERIFIER
#include <map>
#include <bpftime-verifier.hpp>
#endif

namespace bpftime
{
struct bpftime_helper_info {
	unsigned int index = 0;
	// Non-owning pointer; must outlive the helper group or attach context.
	const char *name = nullptr;
	bpftime_helper_fn fn{};
};

inline int bpftime_prog::bpftime_prog_register_raw_helper(bpftime_helper_info h)
{
	return bpftime_rs_register(&state, h.index, h.name, h.fn);
}

class bpftime_helper_group {
    public:
	static constexpr bpftime_helper_group get_ufunc_helper_group()
	{
		return bpftime_helper_group(3);
	}
	static constexpr bpftime_helper_group get_kernel_utils_helper_group()
	{
		return bpftime_helper_group(1);
	}
	static constexpr bpftime_helper_group get_shm_maps_helper_group()
	{
		return bpftime_helper_group(2);
	}

	int add_helper_group_to_prog(bpftime_prog *prog) const
	{
		for (const auto &h : entries())
			prog->bpftime_prog_register_raw_helper({ h.id, h.name, h.func });
		return 0;
	}

	std::vector<int32_t> get_helper_ids() const
	{
		std::vector<int32_t> ids;
		for (const auto &h : entries())
			ids.push_back(h.id);
		return ids;
	}

	std::span<const HelperEntry> entries() const
	{
		size_t count;
		auto *data = bpftime_rs_helpers(group, &count);
		return { data, count };
	}

    private:
	unsigned group;
	explicit constexpr bpftime_helper_group(unsigned id) : group(id)
	{
	}
};
static_assert(std::is_trivially_destructible_v<bpftime_helper_group>);
#ifdef ENABLE_BPFTIME_VERIFIER
inline std::map<int32_t, verifier::BpftimeHelperProrotype>
get_ufunc_helper_protos()
{
	using namespace verifier;
	std::map<int32_t, BpftimeHelperProrotype> result;
	for (const auto &h : bpftime_helper_group::get_ufunc_helper_group().entries()) {
		constexpr auto ptr = EBPF_ARGUMENT_TYPE_PTR_TO_READABLE_MEM_OR_NULL;
		auto &entry = result[h.id];
		entry = { h.name, EBPF_RETURN_TYPE_INTEGER, { ptr } };
		if (h.id == 1000) {
			entry.argument_type[0] = EBPF_ARGUMENT_TYPE_ANYTHING;
			entry.argument_type[1] = ptr;
		}
	}
	return result;
}
#endif
} // namespace bpftime
#endif
