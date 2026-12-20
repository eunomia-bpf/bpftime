// SPDX-License-Identifier: MIT
#include "bpf_attach_ctx.hpp"
#include <cerrno>
#include <new>

namespace bpftime
{
bpf_attach_ctx::Backend &bpf_attach_ctx::add_backend(std::span<const int> types)
{
	auto &backend =
		*attach_impl_holders.emplace_back(std::make_unique<Backend>());
	for (int type : types)
		attach_impls[type] = &backend;
	return backend;
}

bpf_attach_ctx::Backend *bpf_attach_ctx::backend_for(int type) const
{
	auto it = attach_impls.find(type);
	return it == attach_impls.end() ? nullptr : it->second;
}

std::optional<bpf_attach_ctx::Impl *>
bpf_attach_ctx::get_attach_impl_by_attach_type(int type)
{
	auto *backend = backend_for(type);
	if (!backend || !backend->impl)
		return {};
	return backend->impl.get();
}

int bpf_attach_ctx::register_ops(std::span<const int> types,
				 const bpftime_attach_ops &ops, void *self)
{
	if (types.empty() || !ops.create_attach_with_ebpf_callback ||
	    !ops.detach_by_id || !ops.parse_private_data ||
	    !ops.free_private_data)
		return -EINVAL;
	auto &backend = add_backend(types);
	backend.ops = ops;
	backend.self = self;
	return 0;
}

void bpf_attach_ctx::register_attach_impl(std::initializer_list<int> &&types,
					  std::unique_ptr<Impl> &&impl,
					  private_data_factory factory)
{
	impl->register_custom_helpers([&](unsigned idx, const char *name,
					  bpftime_helper_fn func) {
		helpers[idx] = { .index = idx, .name = name, .fn = func };
		return 0;
	});
	auto &backend = add_backend(types);
	backend.impl = std::move(impl);
	backend.factory = std::move(factory);
	backend.self = &backend;
	auto &ops = backend.ops;
	using Data = attach::attach_private_data;
	ops.create_attach_with_ebpf_callback = [](void *self,
						  bpftime_attach_run_fn run,
						  void *ctx, const void *data,
						  int type) {
		auto &impl = static_cast<Backend *>(self)->impl;
		auto cb = [run, ctx](void *mem, size_t size, uint64_t *ret) {
			return run(ctx, mem, size, ret);
		};
		return impl->create_attach_with_ebpf_callback(
			cb, *static_cast<const Data *>(data), type);
	};
	ops.detach_by_id = [](void *self, int id) {
		return static_cast<Backend *>(self)->impl->detach_by_id(id);
	};
	ops.parse_private_data = [](void *self, const char *arg, void **out) {
		int err = 0;
		auto data = static_cast<Backend *>(self)->factory(arg, err);
		if (err < 0 || !data)
			return err < 0 ? err : -EINVAL;
		*out = data.release();
		return 0;
	};
	ops.free_private_data = [](void *data) {
		delete static_cast<Data *>(data);
	};
	ops.is_module_mapped = [](void *self, const char *module) {
		return static_cast<Backend *>(self)->impl->is_module_mapped(
			module);
	};
	ops.runs_in_signal_context = backend.impl->runs_in_signal_context();
}

int bpf_attach_ctx::Link::run(void *ctx, void *mem, size_t size, uint64_t *ret)
{
	const auto &link = *static_cast<Link *>(ctx);
	if (auto *signal = attach::current_signal_callback)
		signal->cookie = link.cookie;
	else
		current_thread_bpf_cookie = link.cookie;
	return link.prog->bpftime_prog_exec(mem, size, ret);
}
} // namespace bpftime

bpftime_attach_ctx *bpftime_attach_ctx_create(void)
{
	return new (std::nothrow) bpftime_attach_ctx;
}

int bpftime_attach_ctx_destroy(bpftime_attach_ctx *ctx)
{
	if (!ctx)
		return 0;
	if (int err = ctx->destroy_all(); err < 0)
		return err;
	delete ctx;
	return 0;
}

int bpftime_attach_ctx_register_ops(bpftime_attach_ctx *ctx, const int *types,
				    size_t count, const bpftime_attach_ops *ops,
				    void *self)
{
	return ctx && types && ops ?
		       ctx->register_ops({ types, count }, *ops, self) :
		       -EINVAL;
}

int bpftime_attach_ctx_init_from_handlers(bpftime_attach_ctx *ctx,
					  int *failed_count)
{
	if (!ctx || !bpftime_global_shm_is_initialized()) {
		if (failed_count)
			*failed_count = 0;
		return ctx ? -ENOENT : -EINVAL;
	}
	return ctx->init_attach_ctx_from_handlers(
		bpftime::bpftime_get_runtime_config(), failed_count);
}

int bpftime_attach_ctx_attach_uninstantiated(bpftime_attach_ctx *ctx)
{
	if (!ctx || !bpftime_global_shm_is_initialized())
		return ctx ? -ENOENT : -EINVAL;
	return ctx->attach_uninstantiated_handlers(
		bpftime::bpftime_get_runtime_config());
}

int bpftime_attach_ctx_detach_all(bpftime_attach_ctx *ctx)
{
	return ctx ? ctx->destroy_all_attach_links() : -EINVAL;
}

int bpftime_attach_ctx_destroy_all(bpftime_attach_ctx *ctx)
{
	return ctx ? ctx->destroy_all() : -EINVAL;
}
