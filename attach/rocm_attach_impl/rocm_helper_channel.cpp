// SPDX-License-Identifier: MIT
#include "rocm_helper_channel.hpp"
#include <luthier/HSA/Agent.h>
#include <luthier/HSA/MemoryPool.h>
#include <chrono>
#include <cerrno>
#include <spdlog/spdlog.h>
#include <thread>

namespace bpftime::attach
{
namespace
{
llvm::Error hsa_check(hsa_status_t status)
{
	if (status == HSA_STATUS_SUCCESS)
		return llvm::Error::success();
	return llvm::make_error<llvm::StringError>(
		"ROCm map memory setup failed",
		llvm::inconvertibleErrorCode());
}
} // namespace

void *rocm_helper_channel::thread_main(void *arg)
{
	static_cast<rocm_helper_channel *>(arg)->serve();
	return nullptr;
}

rocm_helper_channel::rocm_helper_channel(
	const luthier::hsa::ApiTableContainer<CoreApiTable> &core,
	const luthier::hsa::ApiTableContainer<AmdExtTable> &api,
	hsa_agent_t agent, const rocm_map_binding &first)
	: amd(api)
{
	init_status = setup(core, agent, first);
}

int rocm_helper_channel::setup(
	const luthier::hsa::ApiTableContainer<CoreApiTable> &core,
	hsa_agent_t agent, const rocm_map_binding &first)
{
	if (!amd.tableSupportsFunction<hsa_amd_memory_lock_to_pool>() ||
	    !amd.tableSupportsFunction<hsa_amd_memory_unlock>() ||
	    !amd.tableSupportsFunction<hsa_amd_memory_pool_allocate>() ||
	    !amd.tableSupportsFunction<hsa_amd_memory_pool_free>() ||
	    !amd.tableSupportsFunction<hsa_amd_agents_allow_access>() ||
	    !amd.tableSupportsFunction<hsa_amd_agent_iterate_memory_pools>() ||
	    !amd.tableSupportsFunction<hsa_amd_memory_pool_get_info>() ||
	    !amd.tableSupportsFunction<hsa_amd_agent_memory_pool_get_info>())
		return -ENOTSUP;
	llvm::SmallVector<hsa_agent_t> cpus;
	if (auto error = luthier::hsa::getAllAgentsWithDeviceType<
		    HSA_DEVICE_TYPE_CPU>(core, cpus)) {
		SPDLOG_WARN("ROCm helper channel: {}",
			    llvm::toString(std::move(error)));
		return -EIO;
	}
	hsa_amd_memory_pool_t pool{};
	for (auto cpu : cpus) {
		auto error = luthier::hsa::agentIterateMemoryPools(
			amd, cpu,
			[&](hsa_amd_memory_pool_t candidate) -> llvm::Error {
				hsa_amd_segment_t segment{};
				uint32_t flags = 0, hops = 0;
				bool alloc = false;
				hsa_amd_memory_pool_access_t access{};
				if (amd.callFunction<
					    hsa_amd_memory_pool_get_info>(
					    candidate,
					    HSA_AMD_MEMORY_POOL_INFO_SEGMENT,
					    &segment) !=
					    HSA_STATUS_SUCCESS ||
				    segment != HSA_AMD_SEGMENT_GLOBAL)
					return llvm::Error::success();
				if (auto error = hsa_check(
					    amd.callFunction<
						    hsa_amd_memory_pool_get_info>(
						    candidate,
						    HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS,
						    &flags));
				    error)
					return error;
				if (auto error = hsa_check(
					    amd.callFunction<
						    hsa_amd_memory_pool_get_info>(
						    candidate,
						    HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
						    &alloc));
				    error)
					return error;
				if (auto error = hsa_check(
					    amd.callFunction<
						    hsa_amd_agent_memory_pool_get_info>(
						    agent, candidate,
						    HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS,
						    &access));
				    error)
					return error;
				if (!(flags &
				      (HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED |
				       HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED)) ||
				    !alloc ||
				    access ==
					    HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED)
					return llvm::Error::success();
				if (auto error = hsa_check(
					    amd.callFunction<
						    hsa_amd_agent_memory_pool_get_info>(
						    agent, candidate,
						    HSA_AMD_AGENT_MEMORY_POOL_INFO_NUM_LINK_HOPS,
						    &hops));
				    error)
					return error;
				std::vector<hsa_amd_memory_pool_link_info_t>
					links(hops);
				if (hops) {
					if (auto error = hsa_check(
						    amd.callFunction<
							    hsa_amd_agent_memory_pool_get_info>(
							    agent, candidate,
							    HSA_AMD_AGENT_MEMORY_POOL_INFO_LINK_INFO,
							    links.data()));
					    error)
						return error;
				}
				for (const auto &link : links)
					if (!link.atomic_support_32bit ||
					    !link.atomic_support_64bit ||
					    !link.coherent_support)
						return llvm::Error::success();
				pool = candidate;
				return llvm::Error::success();
			});
		if (error) {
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
	if (auto error = hsa_check(core.callFunction<hsa_agent_get_info>(
		    agent,
		    static_cast<hsa_agent_info_t>(
			    HSA_AMD_AGENT_INFO_TIMESTAMP_FREQUENCY),
		    &frequency));
	    error) {
		SPDLOG_WARN("ROCm helper channel: {}",
			    llvm::toString(std::move(error)));
		return -EIO;
	}
	if (!frequency || frequency > UINT64_MAX / 5)
		return -EINVAL;
	void *allocation = nullptr;
	if (auto error = hsa_check(amd.callFunction<
		    hsa_amd_memory_pool_allocate>(
		    pool, sizeof(*data), 0, &allocation));
	    error) {
		SPDLOG_WARN("ROCm helper channel: {}",
			    llvm::toString(std::move(error)));
		return -EIO;
	}
	data = new (allocation) rocm_channel_data{};
	data->timeout_ticks = frequency * 5;
	if (auto error = hsa_check(amd.callFunction<
		    hsa_amd_agents_allow_access>(1, &agent, nullptr, data));
	    error) {
		SPDLOG_WARN("ROCm helper channel: {}",
			    llvm::toString(std::move(error)));
		amd.callFunction<hsa_amd_memory_pool_free>(data);
		data = nullptr;
		return -EIO;
	}
	if (auto error = hsa_check(amd.callFunction<
		    hsa_amd_memory_lock_to_pool>(first.segment_base,
						 first.segment_size, &agent, 1,
						 pool, 0, &device_base));
	    error) {
		SPDLOG_WARN("ROCm helper channel: {}",
			    llvm::toString(std::move(error)));
		amd.callFunction<hsa_amd_memory_pool_free>(data);
		data = nullptr;
		return -EIO;
	}
	host_base = first.segment_base;
	segment_size = first.segment_size;
	const int rc = pthread_create(&worker, nullptr, &thread_main, this);
	if (rc != 0) {
		SPDLOG_WARN("ROCm helper channel: cannot start worker thread");
		amd.callFunction<hsa_amd_memory_unlock>(host_base);
		amd.callFunction<hsa_amd_memory_pool_free>(data);
		data = nullptr;
		return -rc;
	}
	worker_started = true;
	return 0;
}

rocm_helper_channel::~rocm_helper_channel()
{
	if (!data)
		return;
	__atomic_store_n(&data->stopped, 1, __ATOMIC_RELEASE);
	if (worker_started)
		pthread_join(worker, nullptr);
	if (host_base)
		amd.callFunction<hsa_amd_memory_unlock>(host_base);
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
	while (active()) {
		if (__atomic_load_n(&data->state, __ATOMIC_ACQUIRE) !=
		    rocm_request) {
			std::this_thread::sleep_for(
				std::chrono::microseconds(20));
			continue;
		}
		const auto op = data->operation;
		uint64_t result = op == 1 ? 0 : uint64_t(-EINVAL);
		if (data->map <
			    __atomic_load_n(&data->map_count, __ATOMIC_ACQUIRE) &&
		    op >= 1 && op <= 3) {
			const auto &binding = maps[data->map];
			result = binding.invoke(op, data->key, data->value,
						data->flags);
			if (op == 1 && result) {
				const auto base =
					reinterpret_cast<uint64_t>(host_base);
				const uint64_t size = binding.info.value_size;
				if (result < base || size > segment_size ||
				    result - base > segment_size - size)
					result = 0;
				else
					result = reinterpret_cast<uint64_t>(
							 device_base) +
						 result - base;
			}
		}
		data->result = result;
		__atomic_store_n(&data->state, rocm_response, __ATOMIC_RELEASE);
	}
}
} // namespace bpftime::attach
