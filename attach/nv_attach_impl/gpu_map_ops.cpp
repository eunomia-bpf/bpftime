// SPDX-License-Identifier: MIT
//
// Copyright (c) 2022, eunomia-bpf org
// All rights reserved.
//
// GPU map glue owned by the NV attach backend: registration of the seven GPU
// map implementations with the runtime's external map ops table, per-map
// device descriptors for the trampoline, and GPU ringbuf draining.
#include "base_attach_impl.hpp"
#include "bpf_map/nv_gpu_array_map.hpp"
#include "bpf_map/nv_gpu_ringbuf_map.hpp"
#include "bpf_map/nv_gpu_shared_hash_map.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "gpu_kernel_shared/array_map_kernel_gpu.hpp"
#include "handler/handler_manager.hpp"
#include "handler/map_handler.hpp"
#include "platform_utils.hpp"
#include <robust_shm_mutex.hpp>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <unistd.h>
#include <variant>
#include <vector>

namespace bpftime
{
namespace {
const bpf_map_handler &handler_of(int id)
{
	auto &shm = shm_holder.global_shared_memory;
	return *std::get_if<bpf_map_handler>(
		&shm.get_manager()->get_handler(id));
}

boost::interprocess::managed_shared_memory &segment_of()
{
	return shm_holder.global_shared_memory.get_managed_segment();
}

// GPU maps set should_lock on the implementation and rely on the handler's
// shared-memory lock, so the external trampolines take that lock exactly
// like the built-in dispatch did.
template <typename Impl, typename Fn>
decltype(auto) with_handler_lock(const bpf_map_handler &handler,
				 bool from_syscall, Fn &&fn)
{
	auto *impl = static_cast<Impl *>(handler.get_map_impl_raw());
	return with_robust_shm_lock(Impl::should_lock, from_syscall,
				    handler.get_map_lock(),
				    [&] { return fn(impl); });
}

template <typename Impl>
void *elem_lookup(int id, const void *key, bool from_syscall)
{
	const auto &handler = handler_of(id);
	return with_handler_lock<Impl>(
		handler, from_syscall,
		[&](Impl *impl) { return impl->elem_lookup(key); });
}

template <typename Impl>
long elem_update(int id, const void *key, const void *value, uint64_t flags,
		 bool from_syscall)
{
	const auto &handler = handler_of(id);
	return with_handler_lock<Impl>(
		handler, from_syscall,
		[&](Impl *impl) {
			return impl->elem_update(key, value, flags);
		});
}

template <typename Impl>
long elem_delete(int id, const void *key, bool from_syscall)
{
	const auto &handler = handler_of(id);
	return with_handler_lock<Impl>(
		handler, from_syscall,
		[&](Impl *impl) { return impl->elem_delete(key); });
}

template <typename Impl>
int map_get_next_key(int id, const void *key, void *next_key,
		     bool from_syscall)
{
	const auto &handler = handler_of(id);
	return with_handler_lock<Impl>(
		handler, from_syscall,
		[&](Impl *impl) {
			return impl->map_get_next_key(key, next_key);
		});
}

template <typename Impl>
void map_free(int id)
{
	// Destroy through the concrete type so ~Impl releases its device
	// buffers and host registrations.
	segment_of().destroy_ptr(
		static_cast<Impl *>(handler_of(id).get_map_impl_raw()));
}

// Lazily create the process CUDA context used while constructing GPU maps.
void ensure_cuda_ctx()
{
	static CUcontext context = nullptr;
	static CUdevice device = 0;
	auto &shm = shm_holder.global_shared_memory;
	shm.set_enable_mock(false);
	// Guard on the context, not the device ordinal: GPU 0 is device 0,
	// so `!device` created (and leaked) a context per map.
	if (!context) {
		cuDeviceGet(&device, 0);
#if CUDA_VERSION >= 13000
		// CUDA 13.0+ uses 4-parameter cuCtxCreate_v4
		cuCtxCreate(&context, nullptr, 0, device);
#else
		// CUDA 12.x and earlier use 3-parameter cuCtxCreate
		cuCtxCreate(&context, 0, device);
#endif
		SPDLOG_INFO("CUDA context for thread {} has been set to {:x}",
			    gettid(), (uintptr_t)context);
		return;
	}
	// cuCtxCreate made the context current on the creating thread; make
	// it current here too when another thread creates a map.
	CUcontext current = nullptr;
	if (cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != context)
		cuCtxPushCurrent(context);
}

uint64_t resolve_thread_count(const bpf_map_attr &attr)
{
	const auto &config = bpftime_get_runtime_config();
	return config.has_map_gpu_thread_count ?
		       config.map_gpu_thread_count :
		       attr.gpu_thread_count;
}

// Construct the implementation, verify its device buffer where applicable and
// hand it to the handler with the same refcount as a built-in map.
template <typename T, typename... Args>
int make_gpu_impl(const bpf_map_handler &handler, Args &&...args)
{
	auto &memory = segment_of();
	auto *impl = shm_construct<T>(
		memory, boost::interprocess::anonymous_instance,
		std::forward<Args>(args)...);
	int rc = 0;
	if constexpr (requires(T *p) { p->get_gpu_mem_buffer(); }) {
		if (impl->get_gpu_mem_buffer() == 0) {
			memory.destroy_ptr(impl);
			rc = -ENOMEM;
		}
	}
	if (rc == 0)
		handler.install_external_map_impl(impl, memory);
	shm_holder.global_shared_memory.set_enable_mock(true);
	return rc;
}

int alloc_shared_hash_map(int id, const char *, bpf_map_attr attr)
{
	ensure_cuda_ctx();
	auto &handler = handler_of(id);
	SPDLOG_INFO("Map {} (nv_gpu_shared_hash_map_impl) shared hashmap", id);
	return make_gpu_impl<nv_gpu_shared_hash_map_impl>(
		handler, segment_of(), attr.max_ents, attr.key_size,
		attr.value_size);
}

int alloc_per_thread_array(int id, const char *name, bpf_map_attr attr)
{
	ensure_cuda_ctx();
	auto thread_count = resolve_thread_count(attr);
	SPDLOG_INFO(
		"Map {} (nv_gpu_device_array_map_impl) has space for thread count {}",
		id, thread_count);
	auto &handler = handler_of(id);
	(void)name;
	return make_gpu_impl<nv_gpu_device_array_map_impl>(
		handler, segment_of(), attr.value_size, attr.max_ents,
		nv_gpu_array_mode::per_thread, thread_count);
}

int alloc_shared_array(int id, const char *, bpf_map_attr attr)
{
	ensure_cuda_ctx();
	auto &handler = handler_of(id);
	SPDLOG_INFO("Map {} (nv_gpu_device_array_map_impl) shared array", id);
	return make_gpu_impl<nv_gpu_device_array_map_impl>(
		handler, segment_of(), attr.value_size, attr.max_ents,
		nv_gpu_array_mode::shared);
}

int alloc_kernel_shared_array(int id, const char *, bpf_map_attr attr)
{
	ensure_cuda_ctx();
	auto &handler = handler_of(id);
	SPDLOG_INFO("Map {} (array_map_kernel_gpu_impl) shared array", id);
	return make_gpu_impl<array_map_kernel_gpu_impl>(
		handler, segment_of(), attr.kernel_bpf_map_id,
		attr.value_size, attr.max_ents);
}

int alloc_gpu_ringbuf(int id, const char *, bpf_map_attr attr)
{
	ensure_cuda_ctx();
	auto thread_count = resolve_thread_count(attr);
	const uint64_t requested_thread_count = thread_count;
	auto &memory = segment_of();
	auto &handler = handler_of(id);
	SPDLOG_INFO(
		"Map {} (nv_gpu_ringbuf_map_impl) has space for thread count {}",
		id, thread_count);
	for (;;) {
		try {
			auto *impl = shm_construct<nv_gpu_ringbuf_map_impl>(
				memory,
				boost::interprocess::anonymous_instance,
				memory, attr.value_size, attr.max_ents,
				thread_count);
			handler.install_external_map_impl(impl, memory);
			break;
		} catch (const boost::interprocess::bad_alloc &) {
			if (thread_count <= 1) {
				shm_holder.global_shared_memory
					.set_enable_mock(true);
				return -ENOMEM;
			}
			thread_count =
				std::max<uint64_t>(1, thread_count / 2);
		}
	}
	if (thread_count != requested_thread_count) {
		SPDLOG_WARN(
			"Clamped GPU ringbuf thread count from {} to {} due to shared memory pressure; override via BPFTIME_MAP_GPU_THREAD_COUNT",
			requested_thread_count, thread_count);
	}
	shm_holder.global_shared_memory.set_enable_mock(true);
	return 0;
}

int alloc_array_host(int id, const char *, bpf_map_attr attr)
{
	auto &handler = handler_of(id);
	SPDLOG_INFO(
		"Map {} (nv_gpu_host_array_map_impl) has space for thread count {}",
		id, attr.gpu_thread_count);
	return make_gpu_impl<nv_gpu_host_array_map_impl>(
		handler, segment_of(), attr.value_size, attr.max_ents,
		attr.gpu_thread_count);
}

int alloc_shared_array_host(int id, const char *, bpf_map_attr attr)
{
	auto &handler = handler_of(id);
	SPDLOG_INFO("Map {} (nv_gpu_host_array_map_impl) shared array", id);
	return make_gpu_impl<nv_gpu_host_array_map_impl>(
		handler, segment_of(), attr.value_size, attr.max_ents);
}

// Device-visible buffer of a GPU map, or null for maps with no device backing.
void *gpu_map_extra_buffer(const bpf_map_handler &map)
{
	void *impl = map.get_map_impl_raw();
	if (impl == nullptr)
		return nullptr;
	switch (map.type) {
	case bpf_map_type::BPF_MAP_TYPE_GPU_HASH_MAP:
		return reinterpret_cast<void *>(
			static_cast<nv_gpu_shared_hash_map_impl *>(impl)
				->get_gpu_mem_buffer());
	case bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP:
	case bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_MAP:
		return reinterpret_cast<void *>(
			static_cast<nv_gpu_device_array_map_impl *>(impl)
				->get_gpu_mem_buffer());
	case bpf_map_type::BPF_MAP_TYPE_GPU_RINGBUF_MAP:
		return reinterpret_cast<void *>(
			static_cast<nv_gpu_ringbuf_map_impl *>(impl)
				->get_gpu_mem_buffer());
	case bpf_map_type::BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP:
		return reinterpret_cast<void *>(
			static_cast<array_map_kernel_gpu_impl *>(impl)
				->try_initialize_for_agent_and_get_mapped_address());
	case bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP:
	case bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP:
		return reinterpret_cast<void *>(
			static_cast<nv_gpu_host_array_map_impl *>(impl)
				->get_gpu_mem_buffer());
	default:
		return nullptr;
	}
}

uint64_t gpu_map_max_thread_count(const bpf_map_handler &map)
{
	void *impl = map.get_map_impl_raw();
	if (impl == nullptr)
		return 0;
	switch (map.type) {
	case bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP:
		return static_cast<nv_gpu_device_array_map_impl *>(impl)
			->get_max_thread_count();
	case bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_MAP:
	case bpf_map_type::BPF_MAP_TYPE_GPU_HASH_MAP:
	case bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP:
		return 1;
	case bpf_map_type::BPF_MAP_TYPE_GPU_RINGBUF_MAP:
		return static_cast<nv_gpu_ringbuf_map_impl *>(impl)
			->get_max_thread_count();
	case bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP:
		return static_cast<nv_gpu_host_array_map_impl *>(impl)
			->get_max_thread_count();
	default:
		return 0;
	}
}

bool is_gpu_map_type(bpf_map_type type)
{
	switch (type) {
	case bpf_map_type::BPF_MAP_TYPE_GPU_HASH_MAP:
	case bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP:
	case bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_MAP:
	case bpf_map_type::BPF_MAP_TYPE_GPU_RINGBUF_MAP:
	case bpf_map_type::BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP:
	case bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP:
	case bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP:
		return true;
	default:
		return false;
	}
}

#define GPU_MAP_OPS(IMPL, ALLOC_FN)                                            \
	bpftime_map_ops {                                                     \
		.alloc_map = ALLOC_FN, .map_free = map_free<IMPL>,           \
		.elem_lookup = elem_lookup<IMPL>,                             \
		.elem_update = elem_update<IMPL>,                             \
		.elem_delete = elem_delete<IMPL>,                             \
		.map_get_next_key = map_get_next_key<IMPL>,                   \
		.get_map_thread_count = gpu_map_thread_count,                 \
	}

} // namespace

uint64_t gpu_map_thread_count(int id)
{
	auto &shm = shm_holder.global_shared_memory;
	auto *handler = std::get_if<bpf_map_handler>(
		&shm.get_manager()->get_handler(id));
	return handler == nullptr ? 0 : gpu_map_max_thread_count(*handler);
}

int nv_poll_gpu_ringbuf_map(int mapfd, void *cb_ctx,
			    void (*fn)(const void *, uint64_t, void *))
{
	auto &shm = shm_holder.global_shared_memory;
	if (!shm.is_map_fd(mapfd)) {
		SPDLOG_ERROR("Expected {} to be a mapfd", mapfd);
		return -1;
	}
	auto *handler = std::get_if<bpf_map_handler>(
		&shm.get_manager()->get_handler(mapfd));
	if (handler == nullptr ||
	    handler->type != bpf_map_type::BPF_MAP_TYPE_GPU_RINGBUF_MAP) {
		SPDLOG_ERROR(
			"Failed to get nv_gpu_ringbuf_map_impl for mapfd {}",
			mapfd);
		return -1;
	}
	auto *impl = static_cast<nv_gpu_ringbuf_map_impl *>(
		handler->get_map_impl_raw());
	return impl->drain_data(
		[&](const void *buf, uint64_t size) { fn(buf, size, cb_ctx); });
}

void nv_create_map_basic_info(
	int filled_size, std::vector<attach::MapBasicInfo> *out)
{
	// Value-initialization zeroes every aggregate field, so entries start
	// disabled with null buffers.
	std::vector<attach::MapBasicInfo> local_basic_info(filled_size);
	const auto &handler_manager =
		*shm_holder.global_shared_memory.get_manager();
	for (size_t i = 0; i < handler_manager.size(); i++) {
		const auto *map = std::get_if<bpf_map_handler>(
			&handler_manager.get_handler(i));
		if (!map)
			continue;
		if (i >= local_basic_info.size()) {
			SPDLOG_ERROR(
				"Too large map fd: {}, max to be {}", i,
				local_basic_info.size());
			out->clear();
			return;
		}
		auto &local = local_basic_info[i];
		void *gpu_buffer = nullptr;
		bool is_gpu_map = is_gpu_map_type(map->type);
		if (is_gpu_map)
			gpu_buffer = gpu_map_extra_buffer(*map);
		if (is_gpu_map && gpu_buffer == nullptr) {
			SPDLOG_ERROR(
				"GPU map fd {} has no device buffer; keeping it disabled instead of handing a null buffer to the device",
				i);
			continue;
		}
		SPDLOG_INFO(
			"Copying map fd {} to device, key size={}, value size={}, max ent={}, map_type = {}, gpu_buffer = {:x}",
			i, map->get_key_size(), map->get_value_size(),
			map->get_max_entries(), (int)map->type,
			(uintptr_t)gpu_buffer);

		local.enabled = true;
		local.key_size = map->get_key_size();
		local.value_size = map->get_value_size();
		local.max_entries = map->get_max_entries();
		local.map_type = (int)map->type;
		local.extra_buffer = gpu_buffer;
		if (is_gpu_map)
			local.max_thread_count = gpu_map_max_thread_count(*map);
	}

	*out = std::move(local_basic_info);
}

void nv_register_gpu_map_ops()
{
	static struct entry {
		int map_type;
		bpftime_map_ops ops;
	} entries[] = {
		{ (int)bpf_map_type::BPF_MAP_TYPE_GPU_HASH_MAP,
		  GPU_MAP_OPS(nv_gpu_shared_hash_map_impl,
			     alloc_shared_hash_map) },
		{ (int)bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP,
		  GPU_MAP_OPS(nv_gpu_device_array_map_impl,
			     alloc_per_thread_array) },
		{ (int)bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_MAP,
		  GPU_MAP_OPS(nv_gpu_device_array_map_impl,
			     alloc_shared_array) },
		{ (int)bpf_map_type::BPF_MAP_TYPE_GPU_RINGBUF_MAP,
		  GPU_MAP_OPS(nv_gpu_ringbuf_map_impl, alloc_gpu_ringbuf) },
		{ (int)bpf_map_type::BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP,
		  GPU_MAP_OPS(array_map_kernel_gpu_impl,
			     alloc_kernel_shared_array) },
		{ (int)bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP,
		  GPU_MAP_OPS(nv_gpu_host_array_map_impl, alloc_array_host) },
		{ (int)bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP,
		  GPU_MAP_OPS(nv_gpu_host_array_map_impl,
			     alloc_shared_array_host) },
	};
	for (auto &[map_type, ops] : entries)
		bpftime_register_map_ops(map_type, &ops);
}

} // namespace bpftime
