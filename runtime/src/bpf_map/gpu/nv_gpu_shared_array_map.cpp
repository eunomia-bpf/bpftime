#include "nv_gpu_shared_array_map.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "nv_gpu_gdrcopy.hpp"
#include "cuda.h"
#include "linux/bpf.h"
#include "spdlog/spdlog.h"
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>

using namespace bpftime;

namespace
{

struct gpu_shared_array_local_entry {
	CUcontext cuda_ctx;
	CUstream agent_stream;
	CUdeviceptr mapped_ptr;
	bool is_owner;
};

shm_local_table<gpu_shared_array_local_entry> g_gpu_shared_array_local_table{};
static_assert(std::is_trivially_destructible_v<
	      decltype(g_gpu_shared_array_local_table)>);

void cleanup_gpu_shared_array_local(gpu_shared_array_local_entry &entry,
				    CUdeviceptr owner_mem) noexcept
{
	CUcontext prev_ctx = nullptr;
	bool switched = false;
	if (entry.cuda_ctx != nullptr) {
		cuCtxGetCurrent(&prev_ctx);
		if (prev_ctx != entry.cuda_ctx) {
			cuCtxSetCurrent(entry.cuda_ctx);
			switched = true;
		}
	}
	if (entry.is_owner) {
		if (owner_mem != 0) {
			if (auto err = cuMemFree(owner_mem);
			    err != CUDA_SUCCESS)
				SPDLOG_WARN(
					"Unable to free CUDA memory for nv_gpu_shared_array_map_impl: {}",
					(int)err);
		}
	} else {
		if (entry.agent_stream != nullptr) {
			cuStreamDestroy(entry.agent_stream);
			entry.agent_stream = nullptr;
		}
		if (entry.mapped_ptr != 0) {
			cuIpcCloseMemHandle(entry.mapped_ptr);
			entry.mapped_ptr = 0;
		}
	}
	if (switched)
		cuCtxSetCurrent(prev_ctx);
}

void cleanup_gpu_shared_array_agent_local(
	gpu_shared_array_local_entry &entry) noexcept
{
	if (!entry.is_owner)
		cleanup_gpu_shared_array_local(entry, 0);
}

bool try_open_ipc_on_device(int d, const CUipcMemHandle &handle,
			    CUdeviceptr &ptr, CUcontext &chosen_ctx,
			    CUdevice &retained_dev) noexcept
{
	CUdevice dev = 0;
	CUcontext ctx = nullptr;
	if (cuDeviceGet(&dev, d) != CUDA_SUCCESS ||
	    cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS || !ctx)
		return false;
	if (cuCtxSetCurrent(ctx) == CUDA_SUCCESS &&
	    cuIpcOpenMemHandle(&ptr, handle,
			       CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS) ==
		    CUDA_SUCCESS &&
	    ptr != 0) {
		chosen_ctx = ctx;
		retained_dev = dev;
		SPDLOG_INFO("Mapped CUDA IPC handle on device {}", d);
		return true;
	}
	ptr = 0;
	cuDevicePrimaryCtxRelease(dev);
	return false;
}

gpu_shared_array_local_entry *
resolve_gpu_shared_array_agent_local(shm_local_key key,
				     const CUipcMemHandle &gpu_mem_handle,
				     int *err_out = nullptr) noexcept
{
	return g_gpu_shared_array_local_table.get_or_init(
		key,
		[&](gpu_shared_array_local_entry &out) noexcept -> int {
			if (auto err = cuInit(0); err != CUDA_SUCCESS) {
				SPDLOG_ERROR("cuInit failed: {}", (int)err);
				return -EINVAL;
			}
			int preferred = -1;
			if (const char *p = std::getenv("BPFTIME_CUDA_DEVICE");
			    p && p[0] != '\0') {
				int v = -1;
				const char *end = p + std::strlen(p);
				auto [pe, ec] = std::from_chars(p, end, v);
				if (ec == std::errc{} && pe == end && v >= 0)
					preferred = v;
			}

			CUdeviceptr ptr = 0;
			CUcontext chosen_ctx = nullptr;
			CUcontext prev_ctx = nullptr;
			CUdevice retained_dev = 0;
			bool has_retained = false;
			cuCtxGetCurrent(&prev_ctx);
			if (prev_ctx != nullptr &&
			    cuIpcOpenMemHandle(
				    &ptr, gpu_mem_handle,
				    CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS) ==
				    CUDA_SUCCESS &&
			    ptr != 0) {
				chosen_ctx = prev_ctx;
			} else {
				ptr = 0;
				int count = 0;
				if (cuDeviceGetCount(&count) != CUDA_SUCCESS ||
				    count <= 0)
					count = 1;
				if (preferred >= 0 &&
				    try_open_ipc_on_device(preferred,
							   gpu_mem_handle, ptr,
							   chosen_ctx,
							   retained_dev)) {
					has_retained = true;
				} else {
					for (int d = 0; d < count; ++d) {
						if (d != preferred &&
						    try_open_ipc_on_device(
							    d, gpu_mem_handle,
							    ptr, chosen_ctx,
							    retained_dev)) {
							has_retained = true;
							break;
						}
					}
				}
			}

			if (ptr == 0 || chosen_ctx == nullptr) {
				if (prev_ctx != nullptr)
					cuCtxSetCurrent(prev_ctx);
				SPDLOG_ERROR(
					"Unable to map CUDA IPC memory for shared array map on any device");
				return -EINVAL;
			}
			CUstream stream = nullptr;
			CUresult err2 = cuStreamCreate(&stream,
						       CU_STREAM_NON_BLOCKING);
			if (err2 != CUDA_SUCCESS || stream == nullptr) {
				cuIpcCloseMemHandle(ptr);
				if (prev_ctx != nullptr)
					cuCtxSetCurrent(prev_ctx);
				if (has_retained)
					cuDevicePrimaryCtxRelease(retained_dev);
				SPDLOG_ERROR(
					"Unable to create CUDA stream for agent: {}",
					(int)err2);
				return -EINVAL;
			}
			if (prev_ctx != nullptr && prev_ctx != chosen_ctx)
				cuCtxSetCurrent(prev_ctx);
			out = { chosen_ctx, stream, ptr, false };
			return 0;
		},
		cleanup_gpu_shared_array_agent_local, err_out);
}

gpu_shared_array_local_entry *
lookup_gpu_shared_array_local(shm_local_key key, const CUipcMemHandle &handle,
			      bool is_agent, CUdeviceptr server_mem,
			      CUdeviceptr &base_out) noexcept
{
	if (server_mem == 0)
		return nullptr;
	auto *local = is_agent ?
			      resolve_gpu_shared_array_agent_local(key, handle) :
			      g_gpu_shared_array_local_table.find(key);
	base_out = is_agent ? (local ? local->mapped_ptr : 0) : server_mem;
	return local;
}

} // namespace

nv_gpu_shared_array_map_impl::nv_gpu_shared_array_map_impl(
	const shm_init_ctx &ctx, uint64_t value_size, uint64_t max_entries)
	: gpu_mem_handle{}, server_gpu_shared_mem(0), value_size(value_size),
	  max_entries(max_entries), value_buffer(ctx.segment_manager())
{
	const bool is_owner = shm_holder.global_shared_memory.get_open_type() !=
			      shm_open_type::SHM_OPEN_ONLY;
	CUcontext owner_ctx = nullptr;
	if (is_owner) {
		cuCtxGetCurrent(&owner_ctx);
		if (!owner_ctx)
			SPDLOG_WARN(
				"Owner CUDA context not set at init; CUDA calls may fail");
	}
	value_buffer.resize(value_size);
	local_key_ = ctx.allocate_local_key();
	auto fail = [&](int err) noexcept {
		if (server_gpu_shared_mem != 0) {
			if (cuMemFree(server_gpu_shared_mem) != CUDA_SUCCESS)
				SPDLOG_WARN(
					"Unable to free CUDA memory for nv_gpu_shared_array_map_impl");
			server_gpu_shared_mem = 0;
		}
		release_local_key(
			value_buffer.get_allocator().get_segment_manager(),
			local_key_);
		local_key_ = {};
		init_err_ = err;
	};
	if (local_key_.gen == 0) {
		SPDLOG_ERROR("GPU shared array local table slot unavailable");
		init_err_ = -ENOSPC;
		return;
	}
	auto total_buffer_size = (uint64_t)value_size * max_entries;
	SPDLOG_INFO(
		"Initializing map type of BPF_MAP_TYPE_GPU_ARRAY_MAP (device), total_buffer_size={}",
		total_buffer_size);
	if (auto err = cuMemAlloc(&server_gpu_shared_mem, total_buffer_size);
	    err != CUDA_SUCCESS) {
		server_gpu_shared_mem = 0;
		SPDLOG_ERROR(
			"Unable to allocate GPU buffer for nv_gpu_shared_array_map_impl: {}",
			(int)err);
		fail(-ENOMEM);
		return;
	}
	if (auto err = cuMemsetD8(server_gpu_shared_mem, 0, total_buffer_size);
	    err != CUDA_SUCCESS) {
		SPDLOG_ERROR("Unable to fill GPU buffer with zero: {}",
			     (int)err);
	}
	if (auto err = cuIpcGetMemHandle(&this->gpu_mem_handle,
					 server_gpu_shared_mem);
	    err != CUDA_SUCCESS) {
		SPDLOG_ERROR(
			"Unable to open CUDA IPC handle for nv_gpu_shared_array_map_impl: {}",
			(int)err);
		fail(-ENOMEM);
		return;
	}
	if (is_owner &&
	    g_gpu_shared_array_local_table.get_or_init(
		    local_key_,
		    [&](gpu_shared_array_local_entry &out) noexcept -> int {
			    out = { owner_ctx, nullptr, server_gpu_shared_mem,
				    true };
			    return 0;
		    },
		    cleanup_gpu_shared_array_agent_local) == nullptr) {
		SPDLOG_ERROR("GPU shared array local table slot unavailable");
		fail(-ENOSPC);
	}
}

void *nv_gpu_shared_array_map_impl::elem_lookup(const void *key)
{
	auto key_val = *(uint32_t *)key;
	if (key_val >= max_entries) {
		errno = ENOENT;
		return nullptr;
	}
	const bool is_agent = shm_holder.global_shared_memory.get_open_type() ==
			      shm_open_type::SHM_OPEN_ONLY;
	CUdeviceptr base = 0;
	auto *local = lookup_gpu_shared_array_local(
		local_key_, gpu_mem_handle, is_agent, server_gpu_shared_mem,
		base);
	if (base == 0 ||
	    (is_agent && (local == nullptr || local->cuda_ctx == nullptr))) {
		errno = EINVAL;
		return nullptr;
	}
	auto total_buffer_size = (uint64_t)value_size * max_entries;
	auto copy_offset_bytes = (uint64_t)key_val * value_size;
	if (bpftime::gpu::gdrcopy::copy_from_device_to_host_with_gdrcopy(
		    this, "BPF_MAP_TYPE_GPU_ARRAY_MAP", base, total_buffer_size,
		    copy_offset_bytes, value_buffer.data(), value_size,
		    value_size)) {
		return value_buffer.data();
	}
	CUcontext target_ctx = local ? local->cuda_ctx : nullptr;
	cuCtxPushCurrent_v2(target_ctx);
	CUresult err = CUDA_SUCCESS;
	if (is_agent) {
		cuMemcpyDtoHAsync_v2(value_buffer.data(),
				     base + copy_offset_bytes, value_size,
				     local->agent_stream);
		err = cuStreamSynchronize(local->agent_stream);
	} else {
		err = cuMemcpyDtoH(value_buffer.data(),
				   base + copy_offset_bytes, value_size);
	}
	cuCtxPopCurrent(&target_ctx);
	if (err != CUDA_SUCCESS) {
		SPDLOG_ERROR("Unable to copy bytes from GPU to host: {}",
			     (int)err);
		return nullptr;
	}
	return value_buffer.data();
}

long nv_gpu_shared_array_map_impl::elem_update(const void *key,
					       const void *value,
					       uint64_t flags)
{
	if (!bpftime::check_update_flags(flags))
		return -1;
	auto key_val = *(uint32_t *)key;
	if ((key_val < max_entries) && flags == BPF_NOEXIST) {
		errno = EEXIST;
		return -1;
	}
	if (key_val >= max_entries) {
		errno = E2BIG;
		return -1;
	}
	const bool is_agent = shm_holder.global_shared_memory.get_open_type() ==
			      shm_open_type::SHM_OPEN_ONLY;
	CUdeviceptr base = 0;
	auto *local = lookup_gpu_shared_array_local(
		local_key_, gpu_mem_handle, is_agent, server_gpu_shared_mem,
		base);
	if (base == 0 ||
	    (is_agent && (local == nullptr || local->cuda_ctx == nullptr))) {
		errno = EINVAL;
		return -1;
	}
	CUcontext target_ctx = local ? local->cuda_ctx : nullptr;
	cuCtxPushCurrent_v2(target_ctx);
	const uint64_t offset = (uint64_t)key_val * value_size;
	CUresult err = CUDA_SUCCESS;
	if (is_agent) {
		cuMemcpyHtoDAsync_v2(base + offset, value, value_size,
				     local->agent_stream);
		err = cuStreamSynchronize(local->agent_stream);
	} else {
		err = cuMemcpyHtoD(base + offset, value, value_size);
	}
	cuCtxPopCurrent(&target_ctx);
	if (err != CUDA_SUCCESS) {
		SPDLOG_ERROR("Unable to copy {} bytes from host to GPU: {}",
			     value_size, (int)err);
		errno = EINVAL;
		return -1;
	}
	return 0;
}

long nv_gpu_shared_array_map_impl::elem_delete(const void *key)
{
	errno = EINVAL;
	return -1;
}

int nv_gpu_shared_array_map_impl::map_get_next_key(const void *key,
						   void *next_key)
{
	auto &next_key_val = *(uint32_t *)next_key;

	if (key == nullptr) {
		next_key_val = 0;
		return 0;
	} else {
		auto key_val = *(uint32_t *)key;
		if (key_val >= max_entries) {
			next_key_val = 0;
			return 0;
		}
		if (key_val + 1 == max_entries) {
			errno = ENOENT;
			return -1;
		}
		next_key_val = key_val + 1;
		return 0;
	}
}

nv_gpu_shared_array_map_impl::~nv_gpu_shared_array_map_impl()
{
	auto total_buffer_size = (uint64_t)value_size * max_entries;
	bpftime::gpu::gdrcopy::destroy_gdrcopy_mapping_for_owner(
		this, "BPF_MAP_TYPE_GPU_ARRAY_MAP", total_buffer_size);
	g_gpu_shared_array_local_table.evict(
		local_key_, [&](gpu_shared_array_local_entry &entry) noexcept {
			cleanup_gpu_shared_array_local(entry,
						       server_gpu_shared_mem);
		});
	release_local_key(value_buffer.get_allocator().get_segment_manager(),
			  local_key_);
}

CUdeviceptr
nv_gpu_shared_array_map_impl::try_initialize_for_agent_and_get_mapped_address()
{
	if (server_gpu_shared_mem == 0)
		return 0;
	if (shm_holder.global_shared_memory.get_open_type() ==
	    shm_open_type::SHM_OPEN_ONLY) {
		auto *local = resolve_gpu_shared_array_agent_local(
			local_key_, gpu_mem_handle);
		return local ? local->mapped_ptr : 0;
	}
	return server_gpu_shared_mem;
}
