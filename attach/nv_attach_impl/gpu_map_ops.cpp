// SPDX-License-Identifier: MIT
//
// Copyright (c) 2022, eunomia-bpf org
// All rights reserved.
//
#include "base_attach_impl.hpp"
#include "bpf_map/nv_gpu_array_map.hpp"
#include "bpf_map/nv_gpu_ringbuf_map.hpp"
#include "bpf_map/nv_gpu_shared_hash_map.hpp"
#include "gpu_kernel_shared/array_map_kernel_gpu.hpp"
#include <bpftime_shm.h>
#include <bpftime_config.hpp>
#include <bpftime_gpu_hooks.hpp>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <memory>
#include <unistd.h>
#include <vector>

namespace bpftime
{
namespace
{
// The slab and its buffers move together when another process opens the state.
struct gpu_map {
	bpf_map_type type;
	pid_t creator;
	alignas(uint64_t) unsigned char data[];
};

gpu_map *live_map(int id)
{
	bpf_map_type type;
	if (bpftime_map_get_info(id, nullptr, nullptr, &type) < 0 ||
	    !bpftime_rs_map_is_gpu(int(type)))
		return nullptr;
	auto *map = static_cast<gpu_map *>(bpftime_map_storage(id));
	return map && map->type == type ? map : nullptr;
}

using reserve_fn = void *(*)(void *, size_t);

template <typename Fn> decltype(auto) visit_gpu_impl(gpu_map &map, Fn &&fn)
{
	void *raw = map.data;
	using enum bpf_map_type;
	switch (map.type) {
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

template <typename Fn> auto with_gpu_impl(int id, bool from_syscall, Fn &&fn)
{
	using Ret = decltype(visit_gpu_impl(std::declval<gpu_map &>(), fn));
	auto *map = live_map(id);
	auto *lock = map ? bpftime_map_lock(id, 0) : nullptr;
	int rc = lock ? bpftime_shm_lock_acquire(lock, from_syscall) : -EBADF;
	if (rc != 0) {
		if constexpr (std::is_pointer_v<Ret>)
			return Ret(nullptr);
		else
			return Ret(rc);
	}
	auto result = visit_gpu_impl(*map, fn);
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

template <typename T, typename... Args>
int make_gpu_impl(void *ctx, reserve_fn reserve, bpf_map_type type,
		  size_t first, size_t second, Args... args)
{
	size_t bytes;
	if (__builtin_add_overflow(sizeof(gpu_map) + sizeof(T), first,
				   &bytes) ||
	    __builtin_add_overflow(bytes, second, &bytes) || bytes > INT64_MAX)
		return -E2BIG;
	static_assert(alignof(T) <= alignof(gpu_map));
	void *base = reserve(ctx, bytes);
	if (!base)
		return -ENOMEM;
	auto *map = new (base) gpu_map{ type, getpid() };
	auto *buffer = map->data + sizeof(T);
	T *impl = new (map->data) T(buffer, args...);
	if constexpr (requires { impl->get_gpu_mem_buffer(); }) {
		if (!impl->get_gpu_mem_buffer()) {
			std::destroy_at(impl);
			return -ENOMEM;
		}
	}
	return 0;
}

void *device_buffer_of(int id, bpf_map_type type)
{
	auto *map = live_map(id);
	if (!map || map->type != type)
		return nullptr;
	if (bpftime_shm_open_type(bpftime_mode()) ==
		    shm_open_type::SHM_OPEN_ONLY &&
	    !bpftime_gpu_register_host_memory())
		return nullptr;
	return visit_gpu_impl(*map, [](auto *impl) {
		return reinterpret_cast<void *>(
			impl->try_initialize_for_agent_and_get_mapped_address());
	});
}
} // namespace

void nv_create_map_basic_info(int filled_size,
			      std::vector<attach::MapBasicInfo> *out)
{
	// Value-initialization zeroes every aggregate field, so entries start
	// disabled with null buffers.
	std::vector<attach::MapBasicInfo> info(filled_size);
	for (size_t i = 0; i < info.size(); ++i) {
		bpf_map_attr attr;
		bpf_map_type type;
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
	using enum bpf_map_type;
	const auto type = static_cast<bpf_map_type>(attr->type);
	const size_t n = attr->max_ents, size = attr->value_size;
	auto threads = std::max<uint64_t>(resolve_thread_count(*attr), 1);
	if (type != BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP &&
	    type != BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP)
		ensure_cuda_ctx();
	size_t bytes;
	switch (type) {
	case BPF_MAP_TYPE_GPU_HASH_MAP:
		if (__builtin_mul_overflow(bpftime_rs_hash_next_prime(n),
					   size_t(attr->key_size) + 4, &bytes))
			return -E2BIG;
		return make_gpu_impl<nv_gpu_shared_hash_map_impl>(
			ctx, reserve, type, size, bytes, unsigned(id), n,
			attr->key_size, size);
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP:
	case BPF_MAP_TYPE_GPU_ARRAY_MAP: {
		const auto mode = type == BPF_MAP_TYPE_GPU_ARRAY_MAP ?
					  nv_gpu_array_mode::shared :
					  nv_gpu_array_mode::per_thread;
		if (mode == nv_gpu_array_mode::shared)
			threads = 1;
		if (__builtin_mul_overflow(size, threads, &bytes) ||
		    (n && bytes > SIZE_MAX / n))
			return -E2BIG;
		return make_gpu_impl<nv_gpu_device_array_map_impl>(
			ctx, reserve, type, bytes, 0, unsigned(id), size, n,
			mode, threads);
	}
	case BPF_MAP_TYPE_GPU_RINGBUF_MAP: {
		size_t entry;
		if (__builtin_mul_overflow(size + sizeof(uint64_t), n,
					   &entry) ||
		    __builtin_add_overflow(entry, sizeof(ringbuf_header),
					   &entry))
			return -E2BIG;
		for (;;) {
			int rc = -ENOMEM;
			if (!__builtin_mul_overflow(entry, threads, &bytes))
				rc = make_gpu_impl<nv_gpu_ringbuf_map_impl>(
					ctx, reserve, type, bytes, 0, size, n,
					threads);
			if (rc != -ENOMEM || threads == 1)
				return rc;
			threads /= 2;
		}
	}
	case BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP:
		return make_gpu_impl<array_map_kernel_gpu_impl>(
			ctx, reserve, type,
			attr->kernel_bpf_map_id ? size : n * size, 0,
			unsigned(id), attr->kernel_bpf_map_id, size, n);
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP:
	case BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP:
		threads = type == BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP ?
				  1 :
				  std::max<uint64_t>(attr->gpu_thread_count, 1);
		if (__builtin_mul_overflow(size * n, threads, &bytes))
			return -E2BIG;
		return make_gpu_impl<nv_gpu_host_array_map_impl>(
			ctx, reserve, type, bytes, 0, size, n, threads);
	default:
		return -EOPNOTSUPP;
	}
}

// Device arrays can retire their process-local views from either side.
static bool destroy_here(const gpu_map &map)
{
	return map.creator == getpid() ||
	       map.type == bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_MAP ||
	       map.type == bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP;
}

extern "C" void bpftime_gpu_map_close(void *data)
{
	auto *map = static_cast<gpu_map *>(data);
	if (!destroy_here(*map))
		visit_gpu_impl(*map, [](auto *impl) {
			if constexpr (requires { impl->release_local_view(); })
				impl->release_local_view();
		});
}

extern "C" void bpftime_gpu_map_destroy(void *data)
{
	auto *map = static_cast<gpu_map *>(data);
	if (destroy_here(*map))
		visit_gpu_impl(*map, [](auto *impl) { std::destroy_at(impl); });
}

extern "C" {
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
	auto *map = live_map(id);
	if (!map)
		return 0;
	return visit_gpu_impl(*map, [](auto *impl) -> uint64_t {
		if constexpr (requires { impl->get_max_thread_count(); })
			return impl->get_max_thread_count();
		return 0;
	});
}

int bpftime_gpu_poll_ringbuf(int mapfd, void *cb_ctx,
			     void (*fn)(const void *, uint64_t, void *))
{
	auto *map = live_map(mapfd);
	if (!map || map->type != bpf_map_type::BPF_MAP_TYPE_GPU_RINGBUF_MAP)
		return -EBADF;
	auto *impl = reinterpret_cast<nv_gpu_ringbuf_map_impl *>(map->data);
	return impl->drain_data(
		[&](const void *buf, uint64_t size) { fn(buf, size, cb_ctx); });
}
} // extern "C"
} // namespace bpftime
