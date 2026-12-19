// SPDX-License-Identifier: MIT
//
// Copyright (c) 2022, eunomia-bpf org
// All rights reserved.
//
// Glue owned by the kernel-user map library: explicit registration of the
// four kernel-user map implementations with the runtime's external map ops
// table, plus the libbpf-backed support hooks the core runtime cannot link.
#include "bpftime_kernel_support.hpp"
#include "bpftime_shm_internal.hpp"
#include "bpftime_shm_safe.hpp"
#include "handler/handler_manager.hpp"
#include "handler/map_handler.hpp"
#include "platform_utils.hpp"
#include "robust_shm_mutex.hpp"
#include <bpf_map/shared/array_map_kernel_user.hpp>
#include <bpf_map/shared/hash_map_kernel_user.hpp>
#include <bpf_map/shared/percpu_array_map_kernel_user.hpp>
#include <bpf_map/shared/perf_event_array_kernel_user.hpp>
#include "spdlog/spdlog.h"
#include <bpf/bpf.h>
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#include <cstring>
#include <unistd.h>
#include <variant>

namespace bpftime
{
namespace
{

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

// Kernel-user maps set should_lock = false, so the lock helper is a direct
// call; it is kept to match the built-in map dispatch semantics exactly.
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
	return with_handler_lock<Impl>(handler, from_syscall, [&](Impl *impl) {
		return impl->elem_lookup(key);
	});
}

template <typename Impl>
long elem_update(int id, const void *key, const void *value, uint64_t flags,
		 bool from_syscall)
{
	const auto &handler = handler_of(id);
	return with_handler_lock<Impl>(handler, from_syscall, [&](Impl *impl) {
		return impl->elem_update(key, value, flags);
	});
}

template <typename Impl>
long elem_delete(int id, const void *key, bool from_syscall)
{
	const auto &handler = handler_of(id);
	return with_handler_lock<Impl>(handler, from_syscall, [&](Impl *impl) {
		return impl->elem_delete(key);
	});
}

template <typename Impl>
int map_get_next_key(int id, const void *key, void *next_key, bool from_syscall)
{
	const auto &handler = handler_of(id);
	return with_handler_lock<Impl>(handler, from_syscall, [&](Impl *impl) {
		return impl->map_get_next_key(key, next_key);
	});
}

template <typename Impl> void map_free(int id)
{
	segment_of().destroy_ptr(
		static_cast<Impl *>(handler_of(id).get_map_impl_raw()));
}

template <typename T, typename... Args>
int make_impl(const bpf_map_handler &handler, Args &&...args)
{
	auto &memory = segment_of();
	auto *impl = shm_construct<T>(memory,
				      boost::interprocess::anonymous_instance,
				      std::forward<Args>(args)...);
	handler.install_external_map_impl(impl, memory);
	return 0;
}

int alloc_array(int id, const char *, bpf_map_attr attr)
{
	auto &handler = handler_of(id);
	return make_impl<array_map_kernel_user_impl>(
		handler, shm_init_ctx(segment_of()),
		static_cast<shm_map_slot>(id), attr.kernel_bpf_map_id,
		attr.value_size, attr.max_ents);
}

int alloc_hash(int id, const char *, bpf_map_attr attr)
{
	auto &handler = handler_of(id);
	return make_impl<hash_map_kernel_user_impl>(
		handler, shm_init_ctx(segment_of()),
		static_cast<shm_map_slot>(id), attr.kernel_bpf_map_id);
}

int alloc_percpu_array(int id, const char *, bpf_map_attr attr)
{
	auto &handler = handler_of(id);
	return make_impl<percpu_array_map_kernel_user_impl>(
		handler, shm_init_ctx(segment_of()),
		static_cast<shm_map_slot>(id), attr.kernel_bpf_map_id);
}

int alloc_perf_event_array(int id, const char *, bpf_map_attr attr)
{
	auto &handler = handler_of(id);
	return make_impl<perf_event_array_kernel_user_impl>(
		handler, shm_init_ctx(segment_of()),
		static_cast<shm_map_slot>(id), 4, 4,
		sysconf(_SC_NPROCESSORS_ONLN), attr.kernel_bpf_map_id);
}

long perf_output(int id, const void *buf, unsigned long size)
{
	auto *impl = static_cast<perf_event_array_kernel_user_impl *>(
		handler_of(id).get_map_impl_raw());
	return impl->output_data_into_kernel(buf, static_cast<size_t>(size));
}

long prog_test_run(int prog_fd, const void *ctx_in, unsigned long ctx_size,
		   unsigned long *retval)
{
	LIBBPF_OPTS(bpf_test_run_opts, run_opts,
		    .ctx_in = const_cast<void *>(ctx_in),
		    .ctx_size_in = ctx_size);
	if (int err = bpf_prog_test_run_opts(prog_fd, &run_opts); err < 0)
		return -errno;
	*retval = run_opts.retval;
	return 0;
}

// Byte offset of member `name` in struct/union `type_id`, looking through
// anonymous members. On success *member_type is the member's resolved type.
long btf_member_offset(const struct btf *btf, int type_id, const char *name,
		       int *member_type)
{
	const struct btf_type *type = btf__type_by_id(btf, type_id);
	if (type == nullptr || (BTF_INFO_KIND(type->info) != BTF_KIND_STRUCT &&
				BTF_INFO_KIND(type->info) != BTF_KIND_UNION))
		return -1;
	const struct btf_member *member = (const struct btf_member *)(type + 1);
	const uint32_t member_count = BTF_INFO_VLEN(type->info);
	for (uint32_t i = 0; i < member_count; i++, member++) {
		const uint32_t bit_offset =
			BTF_INFO_KFLAG(type->info) ?
				BTF_MEMBER_BIT_OFFSET(member->offset) :
				member->offset;
		const long offset = (long)(bit_offset / 8);
		const int resolved = btf__resolve_type(btf, member->type);
		const char *member_name =
			btf__name_by_offset(btf, member->name_off);
		if (member_name != nullptr && member_name[0] != '\0') {
			if (strcmp(member_name, name) != 0)
				continue;
			*member_type = resolved;
			return offset;
		}
		const long inner =
			btf_member_offset(btf, resolved, name, member_type);
		if (inner >= 0)
			return offset + inner;
	}
	return -1;
}

// Kernel BTF may hold several task_struct structs (empty forwards on 5.4
// kernels), so scan every non-empty candidate instead of a name lookup.
void resolve_task_layout(kernel_task_layout *out)
{
	struct btf *btf = btf__parse_raw("/sys/kernel/btf/vmlinux");
	if (btf == nullptr || libbpf_get_error(btf) != 0)
		return;
#if defined(__x86_64__)
	const char *path[] = { "thread", "fsbase" };
#else
	const char *path[] = { "thread", "uw", "tp_value" };
#endif
	for (__u32 id = 1; id < btf__type_cnt(btf); id++) {
		const struct btf_type *type = btf__type_by_id(btf, id);
		if (type == nullptr ||
		    BTF_INFO_KIND(type->info) != BTF_KIND_STRUCT ||
		    BTF_INFO_VLEN(type->info) == 0)
			continue;
		const char *name = btf__name_by_offset(btf, type->name_off);
		if (name == nullptr || strcmp(name, "task_struct") != 0)
			continue;
		int64_t size = btf__resolve_size(btf, (int)id);
		if (size >= (int64_t)sizeof(void *))
			out->task_size = (unsigned long)size;
		out->pid_offset = out->tgid_offset = -1;
		for (auto field : { std::pair{ "pid", &out->pid_offset },
				    std::pair{ "tgid", &out->tgid_offset } }) {
			int member_type = 0;
			long offset = btf_member_offset(btf, id, field.first,
							&member_type);
			if (offset >= 0 &&
			    (size_t)offset <=
				    out->task_size - sizeof(uint32_t) &&
			    btf__resolve_size(btf, member_type) ==
				    sizeof(uint32_t))
				*field.second = offset;
		}
		long offset = 0;
		int type_id = (int)id;
		for (const char *member : path) {
			long m = btf_member_offset(btf, type_id, member,
						   &type_id);
			if (m < 0) {
				offset = -1;
				break;
			}
			offset += m;
		}
		out->tpbase_offset = offset;
		if (offset >= 0)
			break;
	}
	btf__free(btf);
}

#define KERNEL_MAP_OPS(IMPL, ALLOC)                                            \
	{                                                                      \
		.alloc_map = ALLOC, .map_free = map_free<IMPL>,                \
		.elem_lookup = elem_lookup<IMPL>,                              \
		.elem_update = elem_update<IMPL>,                              \
		.elem_delete = elem_delete<IMPL>,                              \
		.map_get_next_key = map_get_next_key<IMPL>,                    \
	}

const struct entry {
	int map_type;
	bpftime_map_ops ops;
} entries[] = {
	{ (int)bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_ARRAY,
	  KERNEL_MAP_OPS(array_map_kernel_user_impl, alloc_array) },
	{ (int)bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_HASH,
	  KERNEL_MAP_OPS(hash_map_kernel_user_impl, alloc_hash) },
	{ (int)bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_PERCPU_ARRAY,
	  KERNEL_MAP_OPS(percpu_array_map_kernel_user_impl,
			 alloc_percpu_array) },
	{ (int)bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_PERF_EVENT_ARRAY,
	  { .alloc_map = alloc_perf_event_array,
	    .map_free = map_free<perf_event_array_kernel_user_impl>,
	    .elem_lookup = elem_lookup<perf_event_array_kernel_user_impl>,
	    .elem_update = elem_update<perf_event_array_kernel_user_impl>,
	    .elem_delete = elem_delete<perf_event_array_kernel_user_impl>,
	    .map_get_next_key =
		    map_get_next_key<perf_event_array_kernel_user_impl>,
	    .perf_output = perf_output } },
};
#undef KERNEL_MAP_OPS

} // namespace

extern "C" void bpftime_kernel_user_map_initialize(void)
{
	for (const auto &[map_type, ops] : entries)
		bpftime_register_map_ops(map_type,
					 const_cast<bpftime_map_ops *>(&ops));
	static const kernel_support_hooks hooks{
		.prog_test_run = prog_test_run,
		.resolve_task_layout = resolve_task_layout,
	};
	bpftime_set_kernel_support_hooks(&hooks);
}

} // namespace bpftime
