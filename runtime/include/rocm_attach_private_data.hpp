#ifndef _ROCM_ATTACH_PRIVATE_DATA_HPP
#define _ROCM_ATTACH_PRIVATE_DATA_HPP

#include "attach_private_data.hpp"
#include "ebpf_inst.h"
#include "base_attach_impl.hpp"
#include <vector>
#include <string>
namespace bpftime
{
namespace attach
{
struct rocm_map_binding {
	int fd;
	MapBasicInfo info{};
	void *segment_base;
	size_t segment_size;
	// Captures a retained map implementation, not a reusable fd. Lookup
	// returns its host address; the channel translates it for the GPU.
	std::function<uint64_t(unsigned, uint32_t, const void *, uint64_t)>
		invoke;
};
struct rocm_attach_private_data final : public attach_private_data {
	std::string func_name;
	std::vector<ebpf_inst> instructions;
	std::vector<rocm_map_binding> maps;
	bool is_ret_probe = false;
	int initialize_from_string(const std::string_view &sv) override;
};
} // namespace attach
} // namespace bpftime

#endif
