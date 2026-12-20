/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_prog.hpp"
#include "handler/map_handler.hpp"
#include "handler/perf_event_handler.hpp"
#include "spdlog/spdlog.h"
#include <cstddef>
#include <optional>
#include <errno.h>
#include <bpftime_shm_internal.hpp>
#include <bpftime_runtime_rs.h>
#include <variant>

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
int bpftime_link_create(int fd, struct bpf_link_create_args *args)
{
	return shm_holder.global_shared_memory.add_bpf_link(fd, args);
}

int bpftime_progs_create(int fd, const ebpf_inst *insn, size_t insn_cnt,
			 const char *prog_name, int prog_type)
{
	return shm_holder.global_shared_memory.add_bpf_prog(
		fd, insn, insn_cnt, prog_name, prog_type);
}

int bpftime_maps_create(int fd, const char *name, bpftime::bpf_map_attr attr)
{
	return shm_holder.global_shared_memory.add_bpf_map(fd, name, attr);
}

int bpftime_translate_shared_map_type_to_kernel_map_type(int ty)
{
	return shm_holder.global_shared_memory
		.translate_shared_map_type_to_kernel_map_type(ty);
}

int bpftime_maps_dup(int oldfd, int newfd)
{
	return shm_holder.global_shared_memory.dup_bpf_map(oldfd, newfd);
}

uint32_t bpftime_map_value_size_from_syscall(int fd)
{
	return shm_holder.global_shared_memory.bpf_map_value_size(fd);
}

int bpftime_helper_map_get_next_key(int fd, const void *key, void *next_key)
{
	return shm_holder.global_shared_memory.bpf_map_get_next_key(
		fd, key, next_key, false);
}

const void *bpftime_map_lookup_elem_with_origin(int fd, const void *key,
						bool from_syscall)
{
	return shm_holder.global_shared_memory.bpf_map_lookup_elem(
		fd, key, from_syscall);
}

const void *bpftime_map_lookup_elem(int fd, const void *key)
{
	return bpftime_map_lookup_elem_with_origin(fd, key, true);
}

long bpftime_map_update_elem_with_origin(int fd, const void *key,
					 const void *value, uint64_t flags,
					 bool from_syscall)
{
	return shm_holder.global_shared_memory.bpf_map_update_elem(
		fd, key, value, flags, from_syscall);
}

long bpftime_map_update_elem(int fd, const void *key, const void *value,
			     uint64_t flags)
{
	return bpftime_map_update_elem_with_origin(fd, key, value, flags, true);
}

long bpftime_map_delete_elem_with_origin(int fd, const void *key,
					 bool from_syscall)
{
	return shm_holder.global_shared_memory.bpf_delete_elem(fd, key,
							       from_syscall);
}

long bpftime_map_delete_elem(int fd, const void *key)
{
	return bpftime_map_delete_elem_with_origin(fd, key, true);
}

long bpftime_map_lookup_and_delete_elem(int fd, const void *key, void *value)
{
	return shm_holder.global_shared_memory
		.bpf_map_lookup_and_delete_elem(fd, key, value, true);
}

long bpftime_map_push_elem(int fd, const void *value, uint64_t flags)
{
	return shm_holder.global_shared_memory.bpf_map_push_elem(fd, value,
								 flags, true);
}

long bpftime_map_pop_elem(int fd, void *value)
{
	return shm_holder.global_shared_memory.bpf_map_pop_elem(fd, value,
								true);
}

long bpftime_map_peek_elem(int fd, void *value)
{
	return shm_holder.global_shared_memory.bpf_map_peek_elem(fd, value,
								true);
}

int bpftime_map_get_next_key(int fd, const void *key, void *next_key)
{
	return shm_holder.global_shared_memory.bpf_map_get_next_key(
		fd, key, next_key, true);
}

int bpftime_uprobe_create(int fd, int pid, const char *name, uint64_t offset,
			  bool retprobe, size_t ref_ctr_off)
{
	return shm_holder.global_shared_memory.add_uprobe(
		fd, pid, name, offset, retprobe, ref_ctr_off);
}
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
int bpftime_rocm_attach_create(int fd, const char *func_name, bool retprobe)
{
	return shm_holder.global_shared_memory.add_rocm_attach(
		fd == -1 ? std::optional<int>() : fd, func_name, retprobe);
}
#endif
int bpftime_kprobe_create(int fd, const char *func_name, uint64_t addr,
			  bool retprobe, size_t ref_ctr_off)
{
	return shm_holder.global_shared_memory.add_kprobe(
		fd == -1 ? std::optional<int>() : fd, func_name, addr, retprobe,
		ref_ctr_off);
}
int bpftime_tracepoint_create(int fd, int pid, int32_t tp_id)
{
	return shm_holder.global_shared_memory.add_tracepoint(fd, pid, tp_id);
}

int bpftime_perf_event_enable(int fd)
{
	return shm_holder.global_shared_memory.perf_event_enable(fd);
}

int bpftime_perf_event_disable(int fd)
{
	return shm_holder.global_shared_memory.perf_event_disable(fd);
}

int bpftime_attach_perf_to_bpf(int perf_fd, int bpf_fd)
{
	return shm_holder.global_shared_memory.attach_perf_to_bpf(
		-1, perf_fd, bpf_fd, {});
}

int bpftime_attach_perf_to_bpf_with_cookie(int perf_fd, int bpf_fd,
					   uint64_t cookie)
{
	return shm_holder.global_shared_memory.attach_perf_to_bpf(
		-1, perf_fd, bpf_fd, cookie);
}

int bpftime_get_current_thread_cookie(uint64_t *out)
{
	if (current_thread_bpf_cookie.has_value()) {
		*out = *current_thread_bpf_cookie;
		return 1;
	}
	return 0;
}

void bpftime_close(int fd)
{
	shm_holder.global_shared_memory.close_fd(fd);
}

static const bpftime::bpf_map_handler *get_map_handler_or_null(int fd)
{
	auto &shm = shm_holder.global_shared_memory;
	if (!shm.get_manager() || !shm.is_map_fd(fd))
		return nullptr;
	return std::get_if<bpftime::bpf_map_handler>(&shm.get_handler(fd));
}

int bpftime_map_get_info(int fd, bpftime::bpf_map_attr *out_attr,
			 const char **out_name, bpftime::bpf_map_type *type)
{
	auto *handler = get_map_handler_or_null(fd);
	if (handler == nullptr) {
		errno = ENOENT;
		return -1;
	}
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
	return shm_holder.global_shared_memory.is_ringbuf_map_fd(fd);
}

int bpftime_is_map_fd(int fd)
{
	return shm_holder.global_shared_memory.is_map_fd(fd);
}

int bpftime_is_perf_event_fd(int fd)
{
	return shm_holder.global_shared_memory.is_perf_event_handler_fd(fd);
}

int bpftime_is_map_referenced_by_prog(int fd)
{
	return shm_holder.global_shared_memory.is_map_referenced_by_prog(fd);
}

int bpftime_is_prog_fd(int fd)
{
	return shm_holder.global_shared_memory.is_prog_fd(fd);
}

void bpftime_bump_async_prog_array_gen(void)
{
	shm_holder.global_shared_memory.bump_async_prog_array_gen();
}

int bpftime_is_array_map(int fd)
{
	return shm_holder.global_shared_memory.is_array_map_fd(fd);
}

void *bpftime_get_array_map_raw_data(int fd)
{
	if (auto array_impl =
		    shm_holder.global_shared_memory.try_get_array_map_impl(fd);
	    array_impl.has_value()) {
		return (*array_impl)->get_raw_data();
	} else {
		errno = EINVAL;

		return nullptr;
	}
}

static ringbuf_map_impl *get_ringbuf_impl_or_einval(int fd)
{
	if (auto ret =
		    shm_holder.global_shared_memory.try_get_ringbuf_map_impl(fd);
	    ret.has_value()) {
		return *ret;
	}
	errno = EINVAL;
	SPDLOG_ERROR("Expected fd {} to be ringbuf map fd ", fd);
	return nullptr;
}

void *bpftime_get_ringbuf_consumer_page(int ringbuf_fd)
{
	auto *impl = get_ringbuf_impl_or_einval(ringbuf_fd);
	return impl ? static_cast<void *>(impl->consumer_pos.get()) : nullptr;
}

void *bpftime_get_ringbuf_producer_page(int ringbuf_fd)
{
	auto *impl = get_ringbuf_impl_or_einval(ringbuf_fd);
	return impl ? static_cast<void *>(impl->producer_pos.get()) : nullptr;
}

void *bpftime_ringbuf_reserve(int fd, uint64_t size)
{
	auto *impl = get_ringbuf_impl_or_einval(fd);
	if (impl == nullptr)
		return nullptr;
	// Same self-healing reserve lock as before, taken at the call site; only
	// the header/position protocol moved into the no_std Rust core.
	robust_shm_lock_guard guard(impl->reserve_lock, "ringbuf reserve");
	if (!guard.owns_lock()) {
		errno = EBUSY;
		return nullptr;
	}
	int rs_err = 0;
	void *sample = bpftime_rs_ringbuf_reserve(
		impl->data.get(), impl->consumer_pos.get(),
		impl->producer_pos.get(), impl->max_ent,
		static_cast<size_t>(size), fd, &rs_err);
	if (sample == nullptr && rs_err != 0)
		errno = -rs_err;
	return sample;
}

uint64_t bpftime_ringbuf_query(int fd, uint64_t flags)
{
	// Called from a helper: no log line for a non-ringbuf fd.
	auto &shm = shm_holder.global_shared_memory;
	if (!shm.is_ringbuf_map_fd(fd))
		return 0;
	auto impl = shm.try_get_ringbuf_map_impl(fd);
	if (!impl.has_value())
		return 0;
	auto *r = *impl;
	return bpftime_rs_ringbuf_query(r->consumer_pos.get(),
				       r->producer_pos.get(), r->max_ent,
				       flags);
}

void bpftime_ringbuf_submit(int fd, void *data, int discard)
{
	if (auto *impl = get_ringbuf_impl_or_einval(fd))
		(void)bpftime_rs_ringbuf_submit(impl->data.get(),
						impl->max_ent, data,
						discard ? 1 : 0);
}

int bpftime_add_software_perf_event(int cpu, int32_t sample_type,
				    int64_t config)
{
	auto &shm = shm_holder.global_shared_memory;
	return shm.add_software_perf_event(cpu, sample_type, config);
}

int bpftime_add_software_perf_event_at(int fd, int cpu, int32_t sample_type,
				       int64_t config)
{
	auto &shm = shm_holder.global_shared_memory;
	return shm.add_software_perf_event(fd, cpu, sample_type, config);
}

int bpftime_configure_software_perf_event(int fd,
					  uint64_t sample_period_or_freq,
					  bool is_freq, int target_pid,
					  bool initially_enabled)
{
	return shm_holder.global_shared_memory.configure_software_perf_event(
		fd, sample_period_or_freq, is_freq, target_pid,
		initially_enabled);
}

int bpftime_add_ureplace_or_override(int fd, int pid, const char *name,
				     uint64_t offset, bool is_replace)
{
	auto &shm = shm_holder.global_shared_memory;
	return shm.add_uprobe_override(fd, pid, name, offset, is_replace);
}

int bpftime_is_software_perf_event(int fd)
{
	return shm_holder.global_shared_memory.is_software_perf_event_handler_fd(
		fd);
}

void *bpftime_get_software_perf_event_raw_buffer(int fd, size_t expected_size,
						 int *err_out)
{
	return shm_holder.global_shared_memory
		.get_software_perf_event_raw_buffer(fd, expected_size, err_out)
		.value_or(nullptr);
}

int bpftime_perf_event_output(int fd, const void *buf, size_t sz)
{
	auto &shm = shm_holder.global_shared_memory;
	if (!shm.is_perf_event_handler_fd(fd)) {
		SPDLOG_ERROR("Expected fd {} to be a perf event handler", fd);
		errno = EINVAL;
		return -1;
	}
	auto *sw = shm.try_get_software_perf_data(fd);
	if (sw != nullptr) {
		SPDLOG_DEBUG("Perf out value to fd {}, sz {}", fd, sz);
		return sw->output_data(buf, sz);
	}
	SPDLOG_ERROR(
		"Expected perf event handler {} to be a software perf event handler",
		fd);
	errno = ENOTSUP;
	return -1;
}

int bpftime_shared_perf_event_output(int map_fd, const void *buf, size_t sz)
{
	SPDLOG_DEBUG("Output data into shared perf event array fd {}", map_fd);
	auto &shm = shm_holder.global_shared_memory;
	if (!shm.is_shared_perf_event_array_map_fd(map_fd)) {
		SPDLOG_ERROR("Expected fd {} to be a shared perf event array",
			     map_fd);
		errno = EINVAL;
		return -1;
	}
	auto *map_handler =
		std::get_if<bpf_map_handler>(&shm.get_handler(map_fd));
	if (map_handler == nullptr)
		return -1;
	// The concrete perf-event array lives in attach/kernel_user_map_impl;
	// reach it only through the weak hook, never by naming its type.
	long err = bpftime_kernel_user_perf_output(
		map_handler->get_map_impl_raw(), buf, sz);
	if (err < 0) {
		errno = -err;
		return -1;
	}
	return 0;
}

int bpftime_is_prog_array(int fd)
{
	return shm_holder.global_shared_memory.is_prog_array_map_fd(fd);
}

const uint64_t INVALID_MAP_PTR = ((uint64_t)0 - 1);

extern "C" uint64_t map_ptr_by_fd(uint32_t fd)
{
	SPDLOG_DEBUG("Call map_ptr_by_fd with fd={}", fd);
	if (!shm_holder.global_shared_memory.get_manager() ||
	    !shm_holder.global_shared_memory.is_map_fd(fd)) {
		errno = ENOENT;
		SPDLOG_ERROR("Expected fd {} to be a map fd (map_ptr_by_fd)",
			     fd);
		// Here we just ignore the wrong maps
		return INVALID_MAP_PTR;
	}
	// Use a convenient way to represent a pointer
	return fd;
}

extern "C" uint64_t map_val(uint64_t map_ptr)
{
	SPDLOG_DEBUG("Call map_val with map_ptr={:x}", map_ptr);
	int fd = (int)map_ptr;
	auto *handler = get_map_handler_or_null(fd);
	if (handler == nullptr) {
		SPDLOG_ERROR("Expected fd {} to be a map fd (map_val call)",
			     fd);
		// here we just ignore the wrong maps
		errno = ENOENT;
		return 0;
	}
	auto size = handler->attr.key_size;
	// Fixed stack buffer: map_val runs during LDDW relocation at load time,
	// so avoid allocating on the host heap.
	alignas(8) char key[512] = {};
	if (size > sizeof(key))
		return 0;
	int res = handler->bpf_map_get_next_key(nullptr, key);
	if (res < 0) {
		errno = ENOENT;
		return 0;
	}
	return (uint64_t)handler->map_lookup_elem(key);
}

int bpftime_add_custom_perf_event(int type, const char *attach_argument)
{
	return shm_holder.global_shared_memory.add_custom_perf_event(
		type, attach_argument);
}

int bpftime_poll_from_ringbuf(int rb_fd, void *ctx,
			      int (*cb)(void *, void *, size_t))
{
	auto *impl = get_ringbuf_impl_or_einval(rb_fd);
	if (impl == nullptr)
		return -EINVAL;
	return bpftime_rs_ringbuf_fetch(impl->data.get(),
				       impl->producer_pos.get(),
				       impl->consumer_pos.get(),
				       impl->max_ent, cb, ctx);
}

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
int bpftime_poll_gpu_ringbuf_map(int mapfd, void *ctx,
				 void (*fn)(const void *, uint64_t, void *))
{
	return bpftime_gpu_poll_ringbuf(mapfd, ctx, fn);
}
#endif
