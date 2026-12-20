#pragma once
#include "bpftime-verifier.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
namespace bpftime::verifier::gpu
{
// Marks a disabled fd slot; callers build one vector slot per map fd.
constexpr uint32_t GPU_MAP_DESCRIPTOR_DISABLED = UINT32_MAX;
std::optional<std::string> verify_gpu_program(
	const void *raw_instructions, size_t num_instructions,
	const std::string &section_name,
	const std::vector<BpftimeMapDescriptor> &map_descriptors = {});
} // namespace bpftime::verifier::gpu
