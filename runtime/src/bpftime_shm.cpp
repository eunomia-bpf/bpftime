/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpf_attach_ctx.hpp"
#include "bpftime_prog.hpp"
#include "spdlog/spdlog.h"
#include <cstddef>
#include <errno.h>
#include <bpftime_shm_internal.hpp>
#include <bpftime_runtime_rs.h>
#if defined(__linux__) && !defined(__x86_64__) && !defined(__aarch64__)
#include <asm/unistd.h>
#include <unistd.h>
#endif

#include <bpftime_gpu_hooks.hpp>
using namespace bpftime;

#if defined(__linux__) && !defined(__x86_64__) && !defined(__aarch64__)
extern "C" long bpftime_raw_bpf_syscall(long cmd, void *attr,
					unsigned long size)
{
	long ret = ::syscall(__NR_bpf, cmd, attr, size);
	return ret < 0 ? -(errno ? errno : EIO) : ret;
}
#endif

// Weak fallbacks for a CPU-only build without the NVIDIA GPU attach backend;
// the backend's strong definitions override these when it is linked.
extern "C" __attribute__((weak)) int
bpftime_gpu_map_alloc(int, const char *, const bpftime::bpf_map_attr *)
{
	return -EOPNOTSUPP;
}
extern "C" __attribute__((weak)) void bpftime_gpu_map_free(int)
{
}
extern "C" __attribute__((weak)) void *bpftime_gpu_map_lookup(int, const void *,
							      bool)
{
	return nullptr;
}
extern "C" __attribute__((weak)) long
bpftime_gpu_map_update(int, const void *, const void *, uint64_t, bool)
{
	return -EOPNOTSUPP;
}
extern "C" __attribute__((weak)) long bpftime_gpu_map_delete(int, const void *,
							     bool)
{
	return -EOPNOTSUPP;
}
extern "C" __attribute__((weak)) int bpftime_gpu_map_next_key(int, const void *,
							      void *, bool)
{
	return -EOPNOTSUPP;
}
extern "C" __attribute__((weak)) uint64_t bpftime_gpu_map_thread_count(int)
{
	return 0;
}

extern "C" __attribute__((weak)) void *bpftime_gpu_create_attach_state(void)
{
	return nullptr;
}
extern "C" __attribute__((weak)) void bpftime_gpu_destroy_attach_state(void *)
{
}
extern "C" __attribute__((weak)) void bpftime_gpu_start_watcher(void *)
{
}
extern "C" __attribute__((weak)) void bpftime_gpu_stop_watcher(void *)
{
}
extern "C" __attribute__((weak)) void *bpftime_gpu_comm_shared_mem(void *)
{
	return nullptr;
}
extern "C" __attribute__((weak)) bool
bpftime_gpu_is_nv_attach_private_data(void *)
{
	return false;
}
extern "C" __attribute__((weak)) int
bpftime_gpu_instantiate_link(void *, void *, void *, const void *, size_t,
			     const char *, int, int *)
{
	return -ENOTSUP;
}
extern "C" __attribute__((weak)) bool bpftime_gpu_register_host_memory(void *,
								       size_t)
{
	return false;
}
extern "C" __attribute__((weak)) void bpftime_gpu_unregister_host_memory(void *)
{
}
extern "C" __attribute__((weak)) void bpftime_gpu_before_shm_unmap(void)
{
}
extern "C" __attribute__((weak)) int
bpftime_gpu_poll_ringbuf(int, void *, void (*)(const void *, uint64_t, void *))
{
	return -ENOTSUP;
}

static bpftime_shm &global_shm() noexcept
{
	return shm_holder.global_shared_memory;
}

int bpftime_progs_create(int fd, const ebpf_inst *insn, size_t insn_cnt,
			 const char *prog_name, int prog_type)
{
	return global_shm().add_bpf_prog(fd, insn, insn_cnt, prog_name,
					 prog_type);
}

int bpftime_maps_create(int fd, const char *name, bpftime::bpf_map_attr attr)
{
	return global_shm().add_bpf_map(fd, name, attr);
}

int bpftime_translate_shared_map_type_to_kernel_map_type(int ty)
{
	return ty == (int)bpf_map_type::BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP ?
		       (int)bpf_map_type::BPF_MAP_TYPE_ARRAY :
		       ty;
}

uint32_t bpftime_map_value_size_from_syscall(int fd)
{
	auto *handler = global_shm().try_get_map_handler(fd);
	return handler ? handler->get_userspace_value_size() : 0;
}

const void *bpftime_map_lookup_elem_with_origin(int fd, const void *key,
						bool from_syscall)
{
	return global_shm().bpf_map_lookup_elem(fd, key, from_syscall);
}

const void *bpftime_map_lookup_elem(int fd, const void *key)
{
	return bpftime_map_lookup_elem_with_origin(fd, key, true);
}

long bpftime_map_update_elem_with_origin(int fd, const void *key,
					 const void *value, uint64_t flags,
					 bool from_syscall)
{
	return global_shm().bpf_map_update_elem(fd, key, value, flags,
						from_syscall);
}

long bpftime_map_update_elem(int fd, const void *key, const void *value,
			     uint64_t flags)
{
	return bpftime_map_update_elem_with_origin(fd, key, value, flags, true);
}

long bpftime_map_delete_elem_with_origin(int fd, const void *key,
					 bool from_syscall)
{
	auto *map = global_shm().try_get_map_handler(fd);
	return map ? map->map_delete_elem(key, from_syscall) : -1;
}

long bpftime_map_delete_elem(int fd, const void *key)
{
	return bpftime_map_delete_elem_with_origin(fd, key, true);
}

extern "C" const void *bpftime_host_map_lookup_percpu(int fd, const void *key,
						      uint32_t cpu) noexcept
{
	auto *map = global_shm().try_get_map_handler(fd);
	return map ? map->map_lookup_percpu_elem(key, cpu) : nullptr;
}

extern "C" long bpftime_host_map_op(int fd, int op, void *a, const void *b,
				    uint64_t flags) noexcept
{
	auto *map = global_shm().try_get_map_handler(fd);
	if (!map)
		return -1;
	if (op == 0)
		return map->map_update_elem(a, b, flags, false);
	if (op == 1)
		return map->map_delete_elem(a, false);
	if (op == 2)
		return map->map_push_elem(a, flags, false);
	return op == 3 ? map->map_pop_elem(a, false) :
			 map->map_peek_elem(a, false);
}

long bpftime_map_lookup_and_delete_elem(int fd, const void *key, void *value)
{
	auto *handler = global_shm().try_get_map_handler(fd);
	return handler ? handler->map_lookup_and_delete_elem(key, value, true) :
			 -1;
}

int bpftime_map_get_next_key(int fd, const void *key, void *next_key)
{
	auto *handler = global_shm().try_get_map_handler(fd);
	return handler ? handler->bpf_map_get_next_key(key, next_key, true) :
			 -1;
}

int bpftime_uprobe_create(int fd, int pid, const char *name, uint64_t offset,
			  bool retprobe, size_t ref_ctr_off)
{
	return global_shm().add_uprobe(fd, pid, name, offset, retprobe,
				       ref_ctr_off);
}

int bpftime_kprobe_create(int fd, const char *func_name, uint64_t addr,
			  bool retprobe, size_t ref_ctr_off)
{
	return global_shm().add_kprobe(fd, func_name, addr, retprobe,
				       ref_ctr_off);
}

int bpftime_perf_event_enable(int fd)
{
	return global_shm().set_perf_event_enabled(fd, true);
}

int bpftime_perf_event_disable(int fd)
{
	return global_shm().set_perf_event_enabled(fd, false);
}

int bpftime_attach_perf_to_bpf(int perf_fd, int bpf_fd)
{
	return global_shm().attach_perf_to_bpf(-1, perf_fd, bpf_fd, {});
}

int bpftime_get_current_thread_cookie(uint64_t *out)
{
	if (auto cookie = bpf_attach_ctx::current_cookie()) {
		*out = *cookie;
		return 1;
	}
	return 0;
}

void bpftime_close(int fd)
{
	global_shm().close_fd(fd);
}

int bpftime_map_get_info(int fd, bpftime::bpf_map_attr *out_attr,
			 const char **out_name, bpftime::bpf_map_type *type)
{
	auto *handler = global_shm().try_get_map_handler(fd);
	if (handler == nullptr)
		return -1;
	if (out_attr)
		*out_attr = handler->attr;
	if (out_name)
		*out_name = handler->name;
	if (type)
		*type = handler->type;
	return 0;
}

int bpftime_is_ringbuf_map(int fd)
{
	return global_shm().find_map_handler(
		       fd, bpf_map_type::BPF_MAP_TYPE_RINGBUF) != nullptr;
}

int bpftime_is_map_fd(int fd)
{
	return global_shm().is_map_fd(fd);
}

int bpftime_is_perf_event_fd(int fd)
{
	return global_shm().find_handler<bpf_perf_event_handler>(fd) != nullptr;
}

int bpftime_is_prog_fd(int fd)
{
	return global_shm().find_handler<bpf_prog_handler>(fd) != nullptr;
}

void bpftime_bump_async_prog_array_gen(void)
{
	if (auto *ring = global_shm().get_async_tail_call_ring())
		ring->prog_array_gen.fetch_add(1, std::memory_order_release);
}

int bpftime_is_array_map(int fd)
{
	return global_shm().find_map_handler(
		       fd, bpf_map_type::BPF_MAP_TYPE_ARRAY) != nullptr;
}

void *bpftime_get_array_map_raw_data(int fd)
{
	auto *map = global_shm().find_map_handler(
		fd, bpf_map_type::BPF_MAP_TYPE_ARRAY);
	if (!map) {
		errno = EINVAL;
		SPDLOG_ERROR("Expected fd {} to be an array map fd", fd);
		return nullptr;
	}
	auto *array = static_cast<array_map_impl *>(map->get_map_impl_raw());
	return array ? array->get_raw_data() : nullptr;
}

static ringbuf_map_impl *get_ringbuf_impl_or_einval(int fd)
{
	auto *ring = global_shm().try_get_ringbuf_map_impl(fd);
	if (!ring) {
		errno = EINVAL;
		SPDLOG_ERROR("Expected fd {} to be ringbuf map fd ", fd);
	}
	return ring;
}

void *bpftime_get_ringbuf_consumer_page(int ringbuf_fd)
{
	auto *impl = get_ringbuf_impl_or_einval(ringbuf_fd);
	return impl ? impl->consumer_pos.get() : nullptr;
}

void *bpftime_get_ringbuf_producer_page(int ringbuf_fd)
{
	auto *impl = get_ringbuf_impl_or_einval(ringbuf_fd);
	return impl ? impl->producer_pos.get() : nullptr;
}

void *bpftime_ringbuf_reserve(int fd, uint64_t size)
{
	auto *impl = global_shm().try_get_ringbuf_map_impl(fd);
	if (!impl)
		return nullptr;
	robust_shm_trylock_guard guard(impl->reserve_lock, 16);
	if (!guard.owns_lock())
		return nullptr;
	return bpftime_rs_ringbuf_reserve(
		impl->data.get(), impl->consumer_pos.get(),
		impl->producer_pos.get(), impl->max_ent,
		static_cast<size_t>(size), fd, nullptr);
}

uint64_t bpftime_ringbuf_query(int fd, uint64_t flags)
{
	// Called from a helper: no log line for a non-ringbuf fd.
	auto *r = global_shm().try_get_ringbuf_map_impl(fd);
	if (!r)
		return 0;
	return bpftime_rs_ringbuf_query(r->consumer_pos.get(),
					r->producer_pos.get(), r->max_ent,
					flags);
}

void bpftime_ringbuf_submit(int fd, void *data, int discard)
{
	if (auto *impl = get_ringbuf_impl_or_einval(fd))
		(void)bpftime_rs_ringbuf_submit(impl->data.get(), impl->max_ent,
						data, discard ? 1 : 0);
}

int bpftime_add_software_perf_event(int cpu, int32_t sample_type,
				    int64_t config)
{
	return bpftime_add_software_perf_event_at(-1, cpu, sample_type, config);
}

int bpftime_is_software_perf_event(int fd)
{
	return global_shm().software_event(fd) != nullptr;
}

void *bpftime_get_software_perf_event_raw_buffer(int fd, size_t expected_size,
						 int *err_out)
{
	if (auto *event = global_shm().software_event(fd)) {
		auto *sw = event->try_get_software_perf_data();
		return sw ? sw->ensure_mmap_buffer(expected_size, err_out) :
			    nullptr;
	}
	SPDLOG_ERROR("Expected {} to be a perf event fd", fd);
	if (err_out)
		*err_out = -EINVAL;
	return nullptr;
}

int bpftime_perf_event_output(int fd, const void *buf, size_t sz)
{
	if (auto *sw = global_shm().try_get_software_perf_data(fd))
		return sw->output_data(buf, sz);
	return bpftime_is_perf_event_fd(fd) ? -ENOTSUP : -EINVAL;
}

int bpftime_shared_perf_event_output(int map_fd, const void *buf, size_t sz)
{
	SPDLOG_DEBUG("Output data into shared perf event array fd {}", map_fd);
	auto *map_handler = global_shm().find_map_handler(
		map_fd,
		bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_PERF_EVENT_ARRAY);
	if (!map_handler) {
		SPDLOG_ERROR("Expected fd {} to be a shared perf event array",
			     map_fd);
		return -EINVAL;
	}
	// The concrete perf-event array lives in attach/kernel_user_map_impl;
	// reach it only through the weak hook, never by naming its type.
	return bpftime_kernel_user_perf_output(
		map_handler->get_map_impl_raw(), buf, sz);
}

int bpftime_is_prog_array(int fd)
{
	return global_shm().find_map_handler(
		       fd, bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY) != nullptr;
}

extern "C" uint64_t map_ptr_by_fd(uint32_t fd)
{
	// LDDW represents a map pointer by its validated fd.
	return global_shm().try_get_map_handler(fd) ? fd : UINT64_MAX;
}

// Only large LDDW relocations need the larger stack frame at load time.
template <size_t N>
static __attribute__((noinline)) uint64_t
first_map_value(const bpf_map_handler &handler)
{
	alignas(8) char key[N] = {};
	if (handler.bpf_map_get_next_key(nullptr, key) < 0)
		return 0;
	return (uint64_t)handler.map_lookup_elem(key);
}

extern "C" uint64_t map_val(uint64_t map_ptr)
{
	constexpr size_t kMaxInlineKey = 4096;
	auto *handler =
		global_shm().try_get_map_handler(static_cast<int>(map_ptr));
	if (!handler || handler->attr.key_size > kMaxInlineKey)
		return 0;
	if (handler->attr.key_size <= 512)
		return first_map_value<512>(*handler);
	return first_map_value<kMaxInlineKey>(*handler);
}

int bpftime_poll_from_ringbuf(int rb_fd, void *ctx,
			      int (*cb)(void *, void *, size_t))
{
	auto *impl = get_ringbuf_impl_or_einval(rb_fd);
	if (impl == nullptr)
		return -EINVAL;
	return bpftime_rs_ringbuf_fetch(impl->data.get(),
					impl->producer_pos.get(),
					impl->consumer_pos.get(), impl->max_ent,
					cb, ctx);
}

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
int bpftime_poll_gpu_ringbuf_map(int mapfd, void *ctx,
				 void (*fn)(const void *, uint64_t, void *))
{
	return bpftime_gpu_poll_ringbuf(mapfd, ctx, fn);
}
#endif
