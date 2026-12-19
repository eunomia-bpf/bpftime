#ifndef _BPFTIME_HELPER_GROUP_HPP
#define _BPFTIME_HELPER_GROUP_HPP
#include <cinttypes>
#include <cstddef>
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

// Checks the concrete implementation as well as the BPF helper number.
bool helper_is_async_signal_safe(unsigned index, void *fn);

class bpftime_helper_group {
    public:
	static constexpr size_t MAX_DYNAMIC_HELPERS = 64;

	constexpr bpftime_helper_group() noexcept = default;
	template <size_t N>
	constexpr bpftime_helper_group(
		const bpftime_helper_info (&entries)[N]) noexcept
		: static_entries(entries), entry_count(N)
	{
	}
	~bpftime_helper_group() = default;

	// Register a helper
	int register_helper(const bpftime_helper_info &info);

	// Utility function to get the UFUNC helper group
	static const bpftime_helper_group &get_ufunc_helper_group();

	// Utility function to get the kernel utilities helper group
	static const bpftime_helper_group &get_kernel_utils_helper_group();

	// Function to register and create a local hash map helper group
	static const bpftime_helper_group &get_shm_maps_helper_group();

	// Add the helper group to the program
	int add_helper_group_to_prog(bpftime_prog *prog) const;
	// Get all helper ids of this helper group
	std::vector<int32_t> get_helper_ids() const;

    private:
	const bpftime_helper_info *entries() const noexcept
	{
		return static_entries ? static_entries : inline_entries;
	}

	const bpftime_helper_info *static_entries = nullptr;
	size_t entry_count = 0;
	bpftime_helper_info inline_entries[MAX_DYNAMIC_HELPERS]{};
};
static_assert(std::is_trivially_destructible_v<bpftime_helper_group>);
#ifdef ENABLE_BPFTIME_VERIFIER
std::map<int32_t, bpftime::verifier::BpftimeHelperProrotype>
get_ufunc_helper_protos();
#endif
} // namespace bpftime
#endif
