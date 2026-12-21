// SPDX-License-Identifier: MIT
//
// Copyright (c) 2022, eunomia-bpf org
// All rights reserved.
//
#include "bpftime_shm.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include <bpf/bpf.h>
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#include <bpf_map/shared/kernel_user_map.hpp>
#include <bpf_map/shared/perf_event_array_kernel_user.hpp>
#include <cerrno>
#include <cstring>
#include <unistd.h>

namespace bpftime
{

namespace
{

bool is_perf_event_array(int map_type) noexcept
{
	return map_type ==
	       (int)bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_PERF_EVENT_ARRAY;
}

} // namespace

static size_t storage_size(bpf_map_attr a)
{
 if(is_perf_event_array(a.type))return sizeof(perf_event_array_kernel_user_impl);
 size_t n=a.type==1006?std::max(1,libbpf_num_possible_cpus()):a.type==1002&&!a.kernel_bpf_map_id?a.max_ents:1;
 return sizeof(kernel_user_map_impl)+((size_t(a.value_size)+7)&~size_t(7))*n;
}
static void init(int id,bpf_map_attr a,void *p)
{
 if(is_perf_event_array(a.type))new(p) perf_event_array_kernel_user_impl(id,4,4,sysconf(_SC_NPROCESSORS_ONLN),a.kernel_bpf_map_id);
 else new(p) kernel_user_map_impl(id,static_cast<bpf_map_type>(a.type),a.kernel_bpf_map_id,a.value_size,a.max_ents);
}
static void destroy(int type,void *p)
{
 if(is_perf_event_array(type))std::destroy_at(static_cast<perf_event_array_kernel_user_impl *>(p));
 else std::destroy_at(static_cast<kernel_user_map_impl *>(p));
}

void *bpftime_kernel_user_map_lookup(int map_type, void *impl,
				     const void *key) noexcept
{
	if (is_perf_event_array(map_type))
		return static_cast<perf_event_array_kernel_user_impl *>(impl)
			->elem_lookup(key);
	return static_cast<kernel_user_map_impl *>(impl)->elem_lookup(key);
}

long bpftime_kernel_user_map_update(int map_type, void *impl,
				    const void *key, const void *value,
				    uint64_t flags) noexcept
{
	if (is_perf_event_array(map_type))
		return static_cast<perf_event_array_kernel_user_impl *>(impl)
			->elem_update(key, value, flags);
	return static_cast<kernel_user_map_impl *>(impl)->elem_update(
		key, value, flags);
}

long bpftime_kernel_user_map_delete(int map_type, void *impl,
				    const void *key) noexcept
{
	if (is_perf_event_array(map_type))
		return static_cast<perf_event_array_kernel_user_impl *>(impl)
			->elem_delete(key);
	return static_cast<kernel_user_map_impl *>(impl)->elem_delete(key);
}

int bpftime_kernel_user_map_next_key(int map_type, void *impl,
				     const void *key, void *next_key) noexcept
{
	if (is_perf_event_array(map_type))
		return static_cast<perf_event_array_kernel_user_impl *>(impl)
			->map_get_next_key(key, next_key);
	return static_cast<kernel_user_map_impl *>(impl)->map_get_next_key(
		key, next_key);
}

long bpftime_kernel_user_perf_output(void *impl, const void *buf,
				     unsigned long size) noexcept
{
	return static_cast<perf_event_array_kernel_user_impl *>(impl)
		->output_data_into_kernel(buf, size);
}

long bpftime_kernel_prog_test_run(int prog_fd, const void *ctx_in,
				  unsigned long ctx_size,
				  unsigned long *retval) noexcept
{
	LIBBPF_OPTS(bpf_test_run_opts, run_opts,
		    .ctx_in = const_cast<void *>(ctx_in),
		    .ctx_size_in = static_cast<__u32>(ctx_size));
	if (int err = bpf_prog_test_run_opts(prog_fd, &run_opts); err < 0)
		return -errno;
	*retval = run_opts.retval;
	return 0;
}

// Byte offset of member `name` in struct/union `type_id`, looking through
// anonymous members. On success *member_type is the member's resolved type.
// Read the BTF UAPI fields directly instead of libbpf's static inline
// accessors in bpf/btf.h: those calls make GCC record the ExternalProject
// build-tree header (build/libbpf/bpf/btf.h) in this TU's gcno, while the
// integrated-test jobs only receive the gcno/gcda artifacts; lcov 2.x then
// aborts coverage capture because the header is absent there.
static long btf_member_offset(const struct btf *btf, int type_id,
			      const char *name, int *member_type)
{
	const struct btf_type *type = btf__type_by_id(btf, type_id);
	if (type == nullptr ||
	    (BTF_INFO_KIND(type->info) != BTF_KIND_STRUCT &&
	     BTF_INFO_KIND(type->info) != BTF_KIND_UNION))
		return -1;
	const struct btf_member *member =
		(const struct btf_member *)(type + 1);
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
bool bpftime_resolve_kernel_task_layout(unsigned long *task_size,
					long *tpbase_offset, long *pid_offset,
					long *tgid_offset) noexcept
{
	struct btf *btf = btf__parse_raw("/sys/kernel/btf/vmlinux");
	if (btf == nullptr || libbpf_get_error(btf) != 0)
		return false;

#if defined(__x86_64__)
	const char *path[] = { "thread", "fsbase" };
#else
	const char *path[] = { "thread", "uw", "tp_value" };
#endif
	bool found = false;
	for (__u32 id = 1; id < btf__type_cnt(btf); id++) {
		const struct btf_type *type = btf__type_by_id(btf, id);
		if (type == nullptr ||
		    BTF_INFO_KIND(type->info) != BTF_KIND_STRUCT ||
		    BTF_INFO_VLEN(type->info) == 0)
			continue;
		const char *name = btf__name_by_offset(btf, type->name_off);
		if (name == nullptr || strcmp(name, "task_struct") != 0)
			continue;
		found = true;
		if (auto size = btf__resolve_size(btf, (int)id);
		    size >= (int64_t)sizeof(void *))
			*task_size = (unsigned long)size;
		*pid_offset = *tgid_offset = -1;
		for (auto field : { std::pair{ "pid", pid_offset },
				   std::pair{ "tgid", tgid_offset } }) {
			int member_type = 0;
			long offset = btf_member_offset(btf, id, field.first,
							&member_type);
			if (offset >= 0 &&
			    (size_t)offset <=
				    *task_size - sizeof(uint32_t) &&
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
		if ((*tpbase_offset = offset) >= 0)
			break;
	}
	btf__free(btf);
	return found;
}

__attribute__((constructor)) static void register_maps()
{
 static struct {
 decltype(&storage_size) a;
 decltype(&init) b;
 decltype(&destroy) c;
 decltype(&bpftime_kernel_user_map_lookup) d;
 decltype(&bpftime_kernel_user_map_update) e;
 decltype(&bpftime_kernel_user_map_delete) f;
 decltype(&bpftime_kernel_user_map_next_key) g;
 decltype(&bpftime_kernel_user_perf_output) h;
 decltype(&bpftime_kernel_prog_test_run) i;
 decltype(&bpftime_resolve_kernel_task_layout) j;
 } hooks{storage_size,init,destroy,bpftime_kernel_user_map_lookup,bpftime_kernel_user_map_update,bpftime_kernel_user_map_delete,bpftime_kernel_user_map_next_key,bpftime_kernel_user_perf_output,bpftime_kernel_prog_test_run,bpftime_resolve_kernel_task_layout}; 
 bpftime_set_hooks(1,&hooks);
}
} // namespace bpftime
