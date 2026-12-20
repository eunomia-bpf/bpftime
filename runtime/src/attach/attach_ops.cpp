// SPDX-License-Identifier: MIT
#include "bpf_attach_ctx.hpp"
#include <cerrno>
#include <new>

namespace bpftime
{
int bpf_attach_ctx::add_backend(std::span<const int> types,
				Backend backend) noexcept
{
	std::lock_guard lock(ctx_mutex);
	for (size_t i = 0; i < backend_count; ++i)
		if (backend.self && backends[i].self == backend.self)
			return -EEXIST;
	if (backend_count == backends.size()) {
		for (int type : types)
			if (backend_for(type))
				return -EEXIST;
		return -ENOMEM;
	}
	auto &slot = backends[backend_count];
	slot = std::move(backend);
	if (slot.impl)
		slot.self = &slot;
	int err = bpftime_rs_attach_publish(&registry, types.data(),
					    types.size(), backend_count);
	if (err < 0) {
		slot = {};
		return err;
	}
	++backend_count;
	return 0;
}

bpf_attach_ctx::Backend *bpf_attach_ctx::backend_for(int type)
{
	int slot = bpftime_rs_attach_lookup(&registry, type);
	return slot < 0 ? nullptr : &backends[slot];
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
				 const bpftime_attach_ops &ops,
				 void *self) noexcept
{
	if (types.empty() || !ops.create_attach_with_ebpf_callback ||
	    !ops.detach_by_id || !ops.parse_private_data ||
	    !ops.free_private_data)
		return -EINVAL;
	if (ops.runs_in_signal_context)
		return -ENOTSUP;
	return add_backend(types, Backend{ ops, self, {}, {} });
}

int bpf_attach_ctx::register_attach_impl(std::initializer_list<int> &&types,
					 std::unique_ptr<Impl> &&impl,
					 private_data_factory factory)
{
	if (!impl || !types.size() || !factory)
		return -EINVAL;
	Backend backend{ {}, nullptr, std::move(impl), std::move(factory) };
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
	return add_backend(types, std::move(backend));
}

int bpf_attach_ctx::Link::run(void *ctx, void *mem, size_t size, uint64_t *ret)
{
	auto &link = *static_cast<Link *>(ctx);
	auto count = link.active.load(std::memory_order_relaxed);
	do {
		if (count & closing)
			return -EBUSY;
	} while (!link.active.compare_exchange_weak(count, count + 1,
						    std::memory_order_acquire,
						    std::memory_order_relaxed));

	auto *signal = attach::current_signal_callback;
	auto &cookie = signal ? signal->cookie : current_thread_bpf_cookie;
	auto saved = std::exchange(cookie, link.cookie);
	auto *previous = std::exchange(current_backend, link.backend);
	int rc = link.prog->bpftime_prog_exec(mem, size, ret);
	current_backend = previous;
	cookie = saved;
	if (link.active.fetch_sub(1, std::memory_order_release) ==
	    (closing | 1))
		link.active.notify_all();
	return rc;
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
				    void *self) noexcept
{
	if (!ctx || !types || !ops)
		return -EINVAL;
	if (count > std::extent_v<decltype(AttachRegistry::types)>)
		return -ENOMEM;
	return ctx->register_ops({ types, count }, *ops, self);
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
