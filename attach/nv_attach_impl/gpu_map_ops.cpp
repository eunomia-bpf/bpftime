// SPDX-License-Identifier: MIT
//
// Copyright (c) 2022, eunomia-bpf org
// All rights reserved.
//
#include "base_attach_impl.hpp"
#include "nv_bridge.hpp"
#include "gpu_kernel_shared/array_map_kernel_gpu.hpp"
#include <bpftime_gpu_hooks.hpp>
#include <spdlog/spdlog.h>
#include <memory>
#include <unistd.h>
#include <vector>

namespace bpftime
{
namespace
{
// The slab and its buffers move together when another process opens the state.
struct gpu_map {
	bpftime_map_type_id type;
	pid_t creator;
	alignas(uint64_t) unsigned char data[];
};

gpu_map *live_map(int id)
{
	bpftime_map_type_id type;
	if (bpftime_map_get_info(id, nullptr, nullptr, &type) < 0 ||
	    !bpftime_rs_map_is_gpu(int(type)))
		return nullptr;
	auto *map = static_cast<gpu_map *>(bpftime_map_storage(id));
	return map && map->type == type ? map : nullptr;
}

using reserve_fn = void *(*)(void *, size_t);

bool agent_side()
{
	return bpftime_shm_open_type(bpftime_mode()) == shm_open_type::SHM_OPEN_ONLY;
}

array_map_kernel_gpu_impl *kernel(gpu_map *map)
{
	return map->type == BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP ?
		reinterpret_cast<array_map_kernel_gpu_impl *>(map->data) : nullptr;
}

template <typename Fn> auto with_gpu_impl(int id, bool from_syscall, Fn &&fn)
{
	auto *map = live_map(id);
	auto *lock = map ? bpftime_map_lock(id, 0) : nullptr;
	int rc = lock ? bpftime_shm_lock_acquire(lock, from_syscall) : -EBADF;
	if (rc != 0) {
		using Ret = decltype(fn(map));
		if constexpr (std::is_pointer_v<Ret>)
			return Ret(nullptr);
		else
			return Ret(rc);
	}
	auto result = fn(map);
	bpftime_shm_lock_release(lock);
	return result;
}

// Lazily create the process CUDA context used while constructing GPU maps.
void ensure_cuda_ctx()
{
	static CUcontext context = nullptr;
	static CUdevice device = 0;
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
	const auto &config = *bpftime_config();
	return config.has_map_gpu_thread_count ? config.map_gpu_thread_count :
						 attr.gpu_thread_count;
}

void *device_buffer_of(int id, bpftime_map_type_id type)
{
	auto *map = live_map(id);
	if (!map || map->type != type)
		return nullptr;
	if (agent_side() && !bpftime_gpu_register_host_memory())
		return nullptr;
	auto *k = kernel(map);
	return reinterpret_cast<void *>(k ?
		k->try_initialize_for_agent_and_get_mapped_address() :
		nv_address(map, agent_side()));
}
} // namespace

void nv_create_map_basic_info(int filled_size,
			      std::vector<attach::MapBasicInfo> *out)
{
	// Value-initialization zeroes every aggregate field, so entries start
	// disabled with null buffers.
	std::vector<attach::MapBasicInfo> info(filled_size);
	for (size_t i = 0; i < info.size(); ++i) {
		bpf_map_attr attr{};
		bpftime_map_type_id type;
		if (bpftime_map_get_info(i, &attr, nullptr, &type) < 0)
			continue;
		bool gpu = bpftime_rs_map_is_gpu(attr.type);
		void *buffer = gpu ? device_buffer_of(i, type) : nullptr;
		if (gpu && !buffer) {
			SPDLOG_ERROR(
				"GPU map fd {} has no device buffer; keeping it disabled instead of handing a null buffer to the device",
				i);
			continue;
		}
		auto &entry = info[i];
		entry.enabled = true;
		entry.key_size = attr.key_size;
		entry.value_size = attr.value_size;
		entry.max_entries = attr.max_ents;
		entry.map_type = attr.type;
		entry.extra_buffer = buffer;
		entry.max_thread_count =
			gpu ? bpftime_gpu_map_thread_count((int)i) : 0;
	}
	*out = std::move(info);
}

extern "C" int bpftime_gpu_map_create(int id, const bpf_map_attr *attr,
				      void *ctx, reserve_fn reserve)
{
	if (unsigned(id) >= MAX_MAX_FD_COUNT)
		return -EBADF;
	const auto type = attr->type;
	const size_t n = attr->max_ents, size = attr->value_size;
	auto threads = resolve_thread_count(*attr);
	if (type != BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP &&
	    type != BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP)
		ensure_cuda_ctx();
	if (type == BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP) {
		size_t len = attr->kernel_bpf_map_id ? size : n * size;
		if (len > INT64_MAX - sizeof(gpu_map) - sizeof(array_map_kernel_gpu_impl))
			return -E2BIG;
		void *base = reserve(ctx, sizeof(gpu_map) + sizeof(array_map_kernel_gpu_impl) + len);
		if (!base)
			return -ENOMEM;
		auto *map = new (base) gpu_map{ type, getpid() };
		new (map->data) array_map_kernel_gpu_impl(
			map->data + sizeof(array_map_kernel_gpu_impl), unsigned(id),
			attr->kernel_bpf_map_id, size, n);
		return 0;
	}
	if (type == BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP)
		threads = attr->gpu_thread_count;
	return nv_map_create(id, type, getpid(), next_gpu_token(), n,
			     attr->key_size, size, threads, ctx, reserve);
}

extern "C" {
void bpftime_gpu_map_close(void *data)
{
	auto *map = static_cast<gpu_map *>(data);
	if (map->creator == getpid())
		return;
	if (auto *k = kernel(map))
		k->release_local_view();
	else if (map->type == BPF_MAP_TYPE_GPU_HASH_MAP)
		nv_release(map, false);
}

void bpftime_gpu_map_destroy(void *data)
{
	auto *map = static_cast<gpu_map *>(data);
	if (auto *k = kernel(map)) {
		if (map->creator == getpid())
			std::destroy_at(k);
	} else if (map->creator == getpid() ||
		   map->type == BPF_MAP_TYPE_GPU_ARRAY_MAP ||
		   map->type == BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP)
		nv_release(map, true);
}

void *bpftime_gpu_map_lookup(int id, const void *key, bool from_syscall)
{
	return with_gpu_impl(id, from_syscall, [&](gpu_map *m) {
		if (auto *k = kernel(m))
			return k->elem_lookup(key);
		uint64_t limit = 0;
#ifdef BPFTIME_ENABLE_GDRCOPY
		const auto &config = *bpftime_config();
		if (config.enable_gpu_gdrcopy) {
			limit = config.gpu_gdrcopy_max_per_key_bytes;
			if (!limit)
				limit = UINT64_MAX;
		}
#endif
		return nv_lookup(m, key, agent_side(), limit);
	});
}

long bpftime_gpu_map_update(int id, const void *key, const void *value,
			    uint64_t flags, bool from_syscall)
{
	return with_gpu_impl(id, from_syscall, [&](gpu_map *m) {
		auto *k = kernel(m);
		return k ? k->elem_update(key, value, flags) :
			   nv_update(m, key, value, flags, agent_side());
	});
}

long bpftime_gpu_map_delete(int id, const void *key, bool from_syscall)
{
	return with_gpu_impl(id, from_syscall, [&](gpu_map *m) {
		auto *k = kernel(m);
		return k ? k->elem_delete(key) : nv_delete(m, key);
	});
}

int bpftime_gpu_map_next_key(int id, const void *key, void *next_key,
			     bool from_syscall)
{
	return with_gpu_impl(id, from_syscall, [&](gpu_map *m) {
		auto *k = kernel(m);
		return k ? k->map_get_next_key(key, next_key) :
			   nv_next(m, key, next_key);
	});
}

uint64_t bpftime_gpu_map_thread_count(int id)
{
	auto *map = live_map(id);
	return map && !kernel(map) ? nv_threads(map) : 0;
}

int bpftime_gpu_poll_ringbuf(int mapfd, void *cb_ctx,
			     void (*fn)(const void *, uint64_t, void *))
{
	auto *map = live_map(mapfd);
	if (!map || map->type != BPF_MAP_TYPE_GPU_RINGBUF_MAP)
		return -EBADF;
	nv_drain(map, cb_ctx, fn);
	return 0;
}
} // extern "C"
} // namespace bpftime
