// SPDX-License-Identifier: MIT
#include "rocm_attach_impl.hpp"
#include <bpftime_attach_ops.h>
#include <cerrno>
#include <new>
#include <string_view>

namespace bpftime::attach
{
static constexpr int probe_type = 1018;

static int parse(void *, const char *arg, void **out)
{
	if (!arg)
		return -EINVAL;
	std::string_view name(arg);
	const bool ret = name.starts_with("rocm:exit:");
	if (!ret && !name.starts_with("rocm:entry:"))
		return -EINVAL;
	auto *data = new (std::nothrow) rocm_attach_data;
	if (!data)
		return -ENOMEM;
	data->func_name = name.substr(ret ? 10 : 11);
	data->is_ret_probe = ret;
	*out = data;
	return 0;
}

extern "C" int bpftime_rocm_register(bpftime_attach_ctx *ctx)
{
	bpftime_attach_ops ops{};
	ops.create_attach_with_ebpf_callback = [](void *self, bpftime_attach_run_fn,
						 void *, const void *arg, int type) {
		if (type != probe_type)
			return -ENOTSUP;
		return static_cast<rocm_attach_impl *>(self)->attach(
			*static_cast<const rocm_attach_data *>(arg));
	};
	ops.detach_by_id = [](void *self, int id) {
		return static_cast<rocm_attach_impl *>(self)->detach_by_id(id);
	};
	ops.parse_private_data = parse;
	ops.free_private_data = [](void *arg) {
		delete static_cast<rocm_attach_data *>(arg);
	};
	ops.destroy = [](void *self) {
		delete static_cast<rocm_attach_impl *>(self);
	};
	auto *impl = new (std::nothrow) rocm_attach_impl;
	if (!impl)
		return -ENOMEM;
	int rc = bpftime_attach_ctx_register_ops(ctx, &probe_type, 1, &ops, impl);
	if (rc < 0)
		delete impl;
	return rc;
}
} // namespace bpftime::attach
