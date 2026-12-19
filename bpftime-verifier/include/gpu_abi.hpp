#pragma once
#include <cstdint>
// GPU eBPF ABI boundaries shared by the SIMT verifier and the load path.
namespace bpftime::verifier::gpu
{
constexpr int32_t GPU_HELPER_ID_BEGIN = 501, GPU_HELPER_ID_END = 511;
constexpr uint32_t GPU_MAP_TYPE_BEGIN = 1500, GPU_MAP_TYPE_END = 1600;
constexpr bool is_gpu_helper_id(int32_t id)
{
	return id >= GPU_HELPER_ID_BEGIN && id <= GPU_HELPER_ID_END;
}
constexpr bool is_gpu_map_type(uint32_t t)
{
	return t >= GPU_MAP_TYPE_BEGIN && t < GPU_MAP_TYPE_END;
}
// Per-thread GPU array maps give every lane its own slot, so a loaded
// value is lane-varying.
constexpr bool is_per_thread_gpu_map_type(uint32_t t)
{
	return t == GPU_MAP_TYPE_BEGIN + 2 || t == GPU_MAP_TYPE_BEGIN + 12;
}
} // namespace bpftime::verifier::gpu
