// SPDX-License-Identifier: MIT
#include "../controller/request_filter.h"
#include <bpftime_shm.h>
#include <bpftime_attach_ops.h>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>

static constexpr int NGINX_REQUEST_FILTER_ATTACH_TYPE = 2001;

static struct filter_link {
	int id = -1;
	bpftime_attach_run_fn run = nullptr;
	void *ctx = nullptr;
	const void *argument = nullptr;
} source;
static std::unique_ptr<bpftime_attach_ctx, decltype(&bpftime_attach_ctx_destroy)>
	ctx{ nullptr, bpftime_attach_ctx_destroy };

extern "C" int nginx_plugin_example_run_filter(const char *url)
{
	if (!source.run)
		return 1;
	request_filter_argument arg{ url, static_cast<const char *>(source.argument) };
	uint64_t result = 0;
	int rc = source.run(source.ctx, &arg, sizeof(arg), &result);
	return rc >= 0 && result != 0;
}

extern "C" int nginx_plugin_example_initialize()
{
	bpftime_initialize_global_shm(SHM_OPEN_ONLY);
	ctx.reset(bpftime_attach_ctx_create());
	if (!ctx)
		return -ENOMEM;
	bpftime_attach_ops ops{};
	ops.create_attach_with_ebpf_callback = [](void *self, bpftime_attach_run_fn run,
						  void *cb_ctx, const void *data, int type) {
		auto *s = static_cast<filter_link *>(self);
		if (s->id != -1 || type != NGINX_REQUEST_FILTER_ATTACH_TYPE) return -1;
		if (!run || !data) return -EINVAL;
		*s = { 1, run, cb_ctx, data };
		return 1;
	};
	ops.detach_by_id = [](void *self, int id) {
		auto *s = static_cast<filter_link *>(self);
		if (id == -1 || s->id != id) return -1;
		*s = {};
		return 0;
	};
	ops.parse_private_data = [](void *, const char *prefix, void **out) {
		*out = strdup(prefix);
		return *out ? 0 : -ENOMEM;
	};
	ops.free_private_data = std::free;
	ops.destroy = [](void *self) { *static_cast<filter_link *>(self) = {}; };
	int rc = bpftime_attach_ctx_register_ops(
		ctx.get(), &NGINX_REQUEST_FILTER_ATTACH_TYPE, 1, &ops, &source);
	if (rc < 0)
		return rc;
	return bpftime_attach_ctx_init_from_handlers(ctx.get(), nullptr);
}
