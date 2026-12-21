// SPDX-License-Identifier: MIT
//
// Copyright (c) 2022, eunomia-bpf org
// All rights reserved.
//
// GPU map glue owned by the NV attach backend. It provides the strong
// definitions of the weak map hooks declared in bpftime_gpu_hooks.hpp: the
// runtime reaches the seven GPU map implementations, their device descriptors
// and GPU ringbuf draining through direct linker symbols instead of a callback
// registry. A single type switch maps a handler to its concrete implementation;
// every GPU impl takes the handler's shared-memory lock, like the built-in
// dispatch did before the move.
#include "base_attach_impl.hpp"
#include "bpf_map/nv_gpu_array_map.hpp"
#include "bpf_map/nv_gpu_ringbuf_map.hpp"
#include "bpf_map/nv_gpu_shared_hash_map.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "gpu_kernel_shared/array_map_kernel_gpu.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include <bpftime_gpu_hooks.hpp>
#include "platform_utils.hpp"
#include <robust_shm_mutex.hpp>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cstdint>
#include <unistd.h>
#include <variant>
#include <vector>

namespace bpftime
{
namespace
{
const bpf_map_handler &handler_of(int id)
{
	return *std::get_if<bpf_map_handler>(
		&shm_holder.global_shared_memory.get_manager()->get_handler(
			id));
}

bpftime::managed_shared_memory &segment_of()
{
	return shm_holder.global_shared_memory.get_managed_segment();
}

// The seven GPU map types owned by this backend.
bool is_gpu_map_type(bpf_map_type type)
{
	using enum bpf_map_type;
	switch (type) {
	case BPF_MAP_TYPE_GPU_HASH_MAP:
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP:
	case BPF_MAP_TYPE_GPU_ARRAY_MAP:
	case BPF_MAP_TYPE_GPU_RINGBUF_MAP:
	case BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP:
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP:
	case BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP:
		return true;
	default:
		return false;
	}
}

// The one place that maps a GPU handler to its concrete implementation pointer
// and runs fn on it. There is no registry struct or callback table; the generic
// lambda keeps the per-operation method call type-safe without a common base.
template <typename Fn>
decltype(auto) visit_gpu_impl(const bpf_map_handler &handler, Fn &&fn)
{
	auto *raw = handler.get_map_impl_raw();
	using enum bpf_map_type;
	switch (handler.type) {
	case BPF_MAP_TYPE_GPU_HASH_MAP:
		return fn(static_cast<nv_gpu_shared_hash_map_impl *>(raw));
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP:
	case BPF_MAP_TYPE_GPU_ARRAY_MAP:
		return fn(static_cast<nv_gpu_device_array_map_impl *>(raw));
	case BPF_MAP_TYPE_GPU_RINGBUF_MAP:
		return fn(static_cast<nv_gpu_ringbuf_map_impl *>(raw));
	case BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP:
		return fn(static_cast<array_map_kernel_gpu_impl *>(raw));
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP:
	case BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP:
		return fn(static_cast<nv_gpu_host_array_map_impl *>(raw));
	default:
		__builtin_unreachable();
	}
}

// All GPU map operations hold the handler's shared-memory lock (every impl sets
// should_lock). One handler fetch, one lock, then the typed dispatch.
template <typename Fn>
decltype(auto) with_gpu_impl(int id, bool from_syscall, Fn &&fn)
{
	const auto &handler = handler_of(id);
	return with_robust_shm_lock(
		true, from_syscall, handler.get_map_lock(),
		[&] { return visit_gpu_impl(handler, std::forward<Fn>(fn)); });
}

// Lazily create the process CUDA context used while constructing GPU maps.
void ensure_cuda_ctx()
{
	static CUcontext context = nullptr;
	static CUdevice device = 0;
	auto &shm = shm_holder.global_shared_memory;
	shm.set_enable_mock(false);
	// Guard on the context, not the device ordinal: GPU 0 is device 0, so
	// `!device` created (and leaked) a context per map.
	if (!context) {
		cuDeviceGet(&device, 0);
#if CUDA_VERSION >= 13000
		cuCtxCreate(&context, nullptr, 0, device);
#else
		cuCtxCreate(&context, 0, device);
#endif
		SPDLOG_INFO("CUDA context for thread {} has been set to {:x}",
			    gettid(), (uintptr_t)context);
		return;
	}
	CUcontext current = nullptr;
	if (cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != context)
		cuCtxPushCurrent(context);
}

uint64_t resolve_thread_count(const bpf_map_attr &attr)
{
	const auto &config = bpftime_get_runtime_config();
	return config.has_map_gpu_thread_count ? config.map_gpu_thread_count :
						 attr.gpu_thread_count;
}

// Construct the implementation, verify its device buffer where applicable and
// hand it to the handler with the same refcount as a built-in map.
template <typename T, typename... Args>
int make_gpu_impl(const bpf_map_handler &handler, Args &&...args)
{
	auto &memory = segment_of();
	auto *impl = shm_construct<T>(memory, bpftime::anonymous_instance,
				      std::forward<Args>(args)...);
	if constexpr (requires(T *p) { p->get_gpu_mem_buffer(); }) {
		if (impl->get_gpu_mem_buffer() == 0) {
			memory.destroy_ptr(impl);
			shm_holder.global_shared_memory.set_enable_mock(true);
			return -ENOMEM;
		}
	}
	handler.install_external_map_impl(impl, memory);
	shm_holder.global_shared_memory.set_enable_mock(true);
	return 0;
}

// Device-backed maps require the process CUDA context before construction.
template <typename T, typename... Args>
int make_device_gpu(int id, Args &&...args)
{
	ensure_cuda_ctx();
	return make_gpu_impl<T>(handler_of(id), segment_of(),
				std::forward<Args>(args)...);
}

int alloc_gpu_ringbuf(int id, const char *, bpf_map_attr attr)
{
	ensure_cuda_ctx();
	auto thread_count = resolve_thread_count(attr);
	const uint64_t requested = thread_count;
	auto &memory = segment_of();
	const auto &handler = handler_of(id);
	for (;;) {
		try {
			auto *impl = shm_construct<nv_gpu_ringbuf_map_impl>(
				memory, bpftime::anonymous_instance, memory,
				attr.value_size, attr.max_ents, thread_count);
			handler.install_external_map_impl(impl, memory);
			break;
		} catch (const std::bad_alloc &) {
			if (thread_count <= 1) {
				shm_holder.global_shared_memory.set_enable_mock(
					true);
				return -ENOMEM;
			}
			thread_count = std::max<uint64_t>(1, thread_count / 2);
		}
	}
	if (thread_count != requested)
		SPDLOG_WARN(
			"Clamped GPU ringbuf thread count from {} to {} due to shared memory pressure; override via BPFTIME_MAP_GPU_THREAD_COUNT",
			requested, thread_count);
	shm_holder.global_shared_memory.set_enable_mock(true);
	return 0;
}

int alloc_array_host(int id, const char *, bpf_map_attr attr)
{
	// The shared host map always exposes one thread slot; only the
	// per-GPU-thread host map sizes itself from the map attribute.
	uint64_t thread_count = 1;
	if ((bpf_map_type)attr.type ==
	    bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP)
		thread_count = attr.gpu_thread_count;
	return make_gpu_impl<nv_gpu_host_array_map_impl>(
		handler_of(id), segment_of(), attr.value_size, attr.max_ents,
		thread_count);
}

// Device-visible buffer for the GPU trampoline. The kernel-shared map names its
// accessor differently and the device pointer is a CUdeviceptr integer, so this
// is an explicit per-type switch rather than the generic elem dispatch.
void *device_buffer_of(const bpf_map_handler &handler)
{
	auto *raw = handler.get_map_impl_raw();
	using enum bpf_map_type;
	switch (handler.type) {
	case BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP:
		return reinterpret_cast<void *>(
			static_cast<array_map_kernel_gpu_impl *>(raw)
				->try_initialize_for_agent_and_get_mapped_address());
	case BPF_MAP_TYPE_GPU_HASH_MAP:
		return reinterpret_cast<void *>(
			static_cast<nv_gpu_shared_hash_map_impl *>(raw)
				->get_gpu_mem_buffer());
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP:
	case BPF_MAP_TYPE_GPU_ARRAY_MAP:
		return reinterpret_cast<void *>(
			static_cast<nv_gpu_device_array_map_impl *>(raw)
				->get_gpu_mem_buffer());
	case BPF_MAP_TYPE_GPU_RINGBUF_MAP:
		return reinterpret_cast<void *>(
			static_cast<nv_gpu_ringbuf_map_impl *>(raw)
				->get_gpu_mem_buffer());
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP:
	case BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP:
		return reinterpret_cast<void *>(
			static_cast<nv_gpu_host_array_map_impl *>(raw)
				->get_gpu_mem_buffer());
	default:
		return nullptr;
	}
}
} // namespace

void nv_create_map_basic_info(int filled_size,
			      std::vector<attach::MapBasicInfo> *out)
{
	// Value-initialization zeroes every aggregate field, so entries start
	// disabled with null buffers.
	std::vector<attach::MapBasicInfo> info(filled_size);
	const auto &manager = *shm_holder.global_shared_memory.get_manager();
	// Standalone descriptors above the device table must not invalidate
	// the maps that the trampoline can address.
	for (size_t i = 0; i < manager.size() && i < info.size(); i++) {
		const auto *map =
			std::get_if<bpf_map_handler>(&manager.get_handler(i));
		if (!map)
			continue;
		void *buffer = device_buffer_of(*map);
		if (is_gpu_map_type(map->type) && !buffer) {
			SPDLOG_ERROR(
				"GPU map fd {} has no device buffer; keeping it disabled instead of handing a null buffer to the device",
				i);
			continue;
		}
		auto &entry = info[i];
		entry.enabled = true;
		entry.key_size = (int)map->get_key_size();
		entry.value_size = (int)map->get_value_size();
		entry.max_entries = (int)map->get_max_entries();
		entry.map_type = (int)map->type;
		entry.extra_buffer = buffer;
		entry.max_thread_count =
			is_gpu_map_type(map->type) ?
				bpftime_gpu_map_thread_count((int)i) :
				0;
	}
	*out = std::move(info);
}

// Strong definitions of the runtime's weak GPU map hooks. The runtime's weak
// fallback symbols are overridden by these when the NVIDIA backend is linked
// whole-archive under BPFTIME_ENABLE_CUDA_ATTACH.
extern "C" {
int bpftime_gpu_map_alloc(int id, const char *name,
			  const bpftime::bpf_map_attr *attr)
{
	using enum bpf_map_type;
	switch ((bpf_map_type)attr->type) {
	case BPF_MAP_TYPE_GPU_HASH_MAP:
		return make_device_gpu<nv_gpu_shared_hash_map_impl>(
			id, attr->max_ents, attr->key_size, attr->value_size);
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP:
		return make_device_gpu<nv_gpu_device_array_map_impl>(
			id, attr->value_size, attr->max_ents,
			nv_gpu_array_mode::per_thread,
			resolve_thread_count(*attr));
	case BPF_MAP_TYPE_GPU_ARRAY_MAP:
		return make_device_gpu<nv_gpu_device_array_map_impl>(
			id, attr->value_size, attr->max_ents,
			nv_gpu_array_mode::shared);
	case BPF_MAP_TYPE_GPU_RINGBUF_MAP:
		return alloc_gpu_ringbuf(id, name, *attr);
	case BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP:
		return make_device_gpu<array_map_kernel_gpu_impl>(
			id, attr->kernel_bpf_map_id, attr->value_size,
			attr->max_ents);
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP:
	case BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP:
		return alloc_array_host(id, name, *attr);
	default:
		return -EOPNOTSUPP;
	}
}

// Destroy through the concrete type so ~Impl releases the device buffer, host
// registrations and gdrcopy pins (a void* teardown would skip the destructor).
void bpftime_gpu_map_free(int id)
{
	const auto &handler = handler_of(id);
	auto &memory = segment_of();
	visit_gpu_impl(handler, [&](auto *impl) { memory.destroy_ptr(impl); });
}

void *bpftime_gpu_map_lookup(int id, const void *key, bool from_syscall)
{
	return with_gpu_impl(id, from_syscall, [&](auto *impl) {
		return impl->elem_lookup(key);
	});
}

long bpftime_gpu_map_update(int id, const void *key, const void *value,
			    uint64_t flags, bool from_syscall)
{
	return with_gpu_impl(id, from_syscall, [&](auto *impl) {
		return impl->elem_update(key, value, flags);
	});
}

long bpftime_gpu_map_delete(int id, const void *key, bool from_syscall)
{
	return with_gpu_impl(id, from_syscall, [&](auto *impl) {
		return impl->elem_delete(key);
	});
}

int bpftime_gpu_map_next_key(int id, const void *key, void *next_key,
			     bool from_syscall)
{
	return with_gpu_impl(id, from_syscall, [&](auto *impl) {
		return impl->map_get_next_key(key, next_key);
	});
}

uint64_t bpftime_gpu_map_thread_count(int id)
{
	const auto &handler = handler_of(id);
	auto *raw = handler.get_map_impl_raw();
	using enum bpf_map_type;
	// Fixed single-slot and zero-slot maps never consult the
	// implementation; the per-thread maps read their constructed count.
	switch (handler.type) {
	case BPF_MAP_TYPE_GPU_HASH_MAP:
	case BPF_MAP_TYPE_GPU_ARRAY_MAP:
	case BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP:
		return 1;
	case BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP:
		return 0;
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP:
		return static_cast<nv_gpu_device_array_map_impl *>(raw)
			->get_max_thread_count();
	case BPF_MAP_TYPE_GPU_RINGBUF_MAP:
		return static_cast<nv_gpu_ringbuf_map_impl *>(raw)
			->get_max_thread_count();
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP:
		return static_cast<nv_gpu_host_array_map_impl *>(raw)
			->get_max_thread_count();
	default:
		return 0;
	}
}

int bpftime_gpu_poll_ringbuf(int mapfd, void *cb_ctx,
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
} // extern "C"

} // namespace bpftime
