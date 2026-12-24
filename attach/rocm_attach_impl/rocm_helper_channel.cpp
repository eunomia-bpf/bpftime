// SPDX-License-Identifier: MIT
#include "rocm_helper_channel.hpp"
#include <luthier/HSA/Agent.h>
#include <luthier/HSA/MemoryPool.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <spdlog/spdlog.h>
#include <thread>

namespace bpftime::attach
{
using namespace luthier::hsa;

void *rocm_helper_channel::thread_main(void *arg)
{
	static_cast<rocm_helper_channel *>(arg)->serve();
	return nullptr;
}

rocm_helper_channel::rocm_helper_channel(
	const ApiTableContainer<CoreApiTable> &core,
	const ApiTableContainer<AmdExtTable> &api, hsa_agent_t gpu,
	const rocm_map_binding &first)
	: amd(api), init_status(setup(core, gpu, first))
{
}

int rocm_helper_channel::setup(const ApiTableContainer<CoreApiTable> &core,
			       hsa_agent_t gpu, const rocm_map_binding &first)
{
	// HSA tables grow by appending slots. The lock entry follows all
	// pool, access and unlock functions used below in the AMD table.
	if (!amd.tableSupportsFunction<hsa_amd_memory_lock_to_pool>())
		return -ENOTSUP;

	llvm::SmallVector<hsa_agent_t> cpus;
	if (llvm::errorToBool(getAllAgentsWithDeviceType<HSA_DEVICE_TYPE_CPU>(
		    core, cpus)))
		return -EIO;

	constexpr auto fine =
		HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED |
		HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED;
	hsa_amd_memory_pool_t pool{};
	auto consider = [&](hsa_amd_memory_pool_t p) -> llvm::Error {
		if (!llvm::expectedToOptional(memoryPoolIsGlobal(amd, p))
			     .value_or(false))
			return llvm::Error::success();
		uint32_t flags, hops;
		bool alloc, access;
		LUTHIER_RETURN_ON_ERROR(
			memoryPoolGetGlobalFlags(amd, p).moveInto(flags));
		LUTHIER_RETURN_ON_ERROR(
			memoryPoolGetRuntimeAllocAllowed(amd, p).moveInto(
				alloc));
		LUTHIER_RETURN_ON_ERROR(
			agentCanAccessMemoryPool(amd, gpu, p).moveInto(access));
		if (!(flags & fine) || !alloc || !access)
			return llvm::Error::success();

		// Every hop must support coherent system-scope channel atomics.
		LUTHIER_RETURN_ON_ERROR(
			agentMemoryPoolGetNumLinkHops(amd, gpu, p)
				.moveInto(hops));
		llvm::SmallVector<hsa_amd_memory_pool_link_info_t> links(hops);
		if (hops &&
		    amd.callFunction<hsa_amd_agent_memory_pool_get_info>(
			    gpu, p, HSA_AMD_AGENT_MEMORY_POOL_INFO_LINK_INFO,
			    links.data()) != HSA_STATUS_SUCCESS)
			return llvm::createStringError(
				"Cannot query ROCm memory links");
		if (std::ranges::all_of(links, [](const auto &link) {
			    return link.atomic_support_32bit &&
				   link.atomic_support_64bit &&
				   link.coherent_support;
		    }))
			pool = p;
		return llvm::Error::success();
	};
	for (auto cpu : cpus) {
		if (auto error = agentIterateMemoryPools(amd, cpu, consider)) {
			SPDLOG_WARN("ROCm helper channel: {}",
				    llvm::toString(std::move(error)));
			return -EIO;
		}
		if (pool.handle)
			break;
	}
	if (!pool.handle)
		return -ENOENT;

	uint64_t frequency = 0;
	constexpr auto clock = static_cast<hsa_agent_info_t>(
		HSA_AMD_AGENT_INFO_TIMESTAMP_FREQUENCY);
	if (core.callFunction<hsa_agent_get_info>(gpu, clock, &frequency) !=
	    HSA_STATUS_SUCCESS)
		return -EIO;
	if (!frequency || frequency > UINT64_MAX / 5)
		return -EINVAL;

	auto allocation = llvm::expectedToOptional(
		memoryPoolAllocate(amd, pool, sizeof(*data)));
	if (!allocation)
		return -EIO;
	data = new (*allocation) rocm_channel_data{};
	data->timeout_ticks = frequency * 5;
	if (llvm::errorToBool(agentsAllowAccess(amd, gpu, data)) ||
	    amd.callFunction<hsa_amd_memory_lock_to_pool>(
		    first.segment_base, first.segment_size, &gpu, 1, pool, 0,
		    &device_base) != HSA_STATUS_SUCCESS)
		return -EIO;

	host_base = first.segment_base;
	segment_size = first.segment_size;
	const int rc = pthread_create(&worker, nullptr, &thread_main, this);
	worker_started = rc == 0;
	return -rc;
}

rocm_helper_channel::~rocm_helper_channel()
{
	// A failed channel is reset immediately by its owner. Only successful
	// locks publish host_base, so a failed worker start also unlocks it.
	if (worker_started) {
		__atomic_store_n(&data->stopped, 1, __ATOMIC_RELEASE);
		pthread_join(worker, nullptr);
	}
	if (host_base)
		amd.callFunction<hsa_amd_memory_unlock>(host_base);
	if (data)
		amd.callFunction<hsa_amd_memory_pool_free>(data);
}

int rocm_helper_channel::bind(const rocm_map_binding &map)
{
	const unsigned count =
		__atomic_load_n(&data->map_count, __ATOMIC_ACQUIRE);
	for (unsigned i = 0; i < count; ++i)
		if (maps[i].fd == map.fd &&
		    maps[i].info.extra_buffer == map.info.extra_buffer)
			return int(i + 1);
	if (count == rocm_max_maps || map.segment_base != host_base ||
	    map.segment_size != segment_size || !map.invoke ||
	    map.info.value_size <= 0 ||
	    map.info.value_size > int(rocm_max_value_size))
		return -EINVAL;
	maps[count] = map;
	data->value_sizes[count] = map.info.value_size;
	__atomic_store_n(&data->map_count, count + 1, __ATOMIC_RELEASE);
	return int(count + 1);
}

void rocm_helper_channel::serve() noexcept
{
	using namespace std::chrono_literals;
	const auto host = reinterpret_cast<uint64_t>(host_base);
	const auto device = reinterpret_cast<uint64_t>(device_base);
	auto dispatch = [&]() -> uint64_t {
		const auto op = data->operation;
		const auto count =
			__atomic_load_n(&data->map_count, __ATOMIC_ACQUIRE);
		if (data->map >= count || op < 1 || op > 3)
			return op == 1 ? 0 : uint64_t(-EINVAL);
		const auto &map = maps[data->map];
		const auto result =
			map.invoke(op, data->key, data->value, data->flags);
		if (op != 1 || !result)
			return result;

		// A lookup may only expose a whole value within the locked
		// segment.
		const uint64_t size = map.info.value_size;
		if (result < host || size > segment_size ||
		    result - host > segment_size - size)
			return 0;
		return device + (result - host);
	};

	while (active()) {
		if (__atomic_load_n(&data->state, __ATOMIC_ACQUIRE) !=
		    rocm_request) {
			std::this_thread::sleep_for(20us);
			continue;
		}
		data->result = dispatch();
		__atomic_store_n(&data->state, rocm_response, __ATOMIC_RELEASE);
	}
}
} // namespace bpftime::attach
