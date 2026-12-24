// SPDX-License-Identifier: MIT
#include "rocm_attach_impl.hpp"
#include <bpftime_attach_ops.h>
#include <llvm/ADT/StringRef.h>
#include <cerrno>
#include <new>

namespace bpftime::attach
{
template <class T> static void destroy(void *object)
{
	delete static_cast<T *>(object);
}

extern "C" int bpftime_rocm_register(bpftime_attach_ctx *ctx)
{
	static constexpr int probe_type = 1018;
	bpftime_attach_ops ops{};
	ops.parse_private_data = [](void *, const char *arg, void **out) {
		llvm::StringRef name(arg ? arg : "");
		const bool ret = name.consume_front("rocm:exit:");
		if (!ret && !name.consume_front("rocm:entry:"))
			return -EINVAL;
		*out = new (std::nothrow) rocm_attach_data{ name.str(), {}, {}, ret };
		return *out ? 0 : -ENOMEM;
	};
	ops.create_attach_with_ebpf_callback = [](void *self, bpftime_attach_run_fn, void *,
						 const void *arg, int type) {
		if (type != probe_type)
			return -ENOTSUP;
		return static_cast<rocm_attach_impl *>(self)->attach(
			*static_cast<const rocm_attach_data *>(arg));
	};
	ops.detach_by_id = [](void *self, int id) {
		return static_cast<rocm_attach_impl *>(self)->detach_by_id(id);
	};
	ops.free_private_data = destroy<rocm_attach_data>;
	ops.destroy = destroy<rocm_attach_impl>;

	auto *impl = new (std::nothrow) rocm_attach_impl;
	if (!impl)
		return -ENOMEM;
	int rc = bpftime_attach_ctx_register_ops(ctx, &probe_type, 1, &ops, impl);
	if (rc < 0)
		delete impl;
	return rc;
}
} // namespace bpftime::attach
