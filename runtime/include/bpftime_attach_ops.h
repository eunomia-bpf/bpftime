// SPDX-License-Identifier: MIT
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
namespace bpftime
{
class bpf_attach_ctx;
}
typedef bpftime::bpf_attach_ctx bpftime_attach_ctx;
extern "C" {
#else
typedef struct bpftime_attach_ctx bpftime_attach_ctx;
#endif

typedef int (*bpftime_attach_run_fn)(void *ctx, void *memory, size_t size,
				     uint64_t *result);

// The backend borrows the callback context and event data until successful
// detach. Return a nonnegative local id on attach, negative errors on failure.
struct bpftime_attach_ops {
	int (*create_attach_with_ebpf_callback)(void *self,
						bpftime_attach_run_fn run,
						void *ctx, const void *data,
						int type);
	int (*detach_by_id)(void *self, int id);
	// Parse once per event. On success the runtime owns data until reset.
	int (*parse_private_data)(void *self, const char *arg, void **data);
	void (*free_private_data)(void *data);
	// Optional. A missing module check means always mapped.
	bool (*is_module_mapped)(void *self, const char *module);
	void (*destroy)(void *self);
	bool runs_in_signal_context;
};

bpftime_attach_ctx *bpftime_attach_ctx_create(void);
// If detaching fails, return the error and leave the context live for retry.
int bpftime_attach_ctx_destroy(bpftime_attach_ctx *ctx);
// Register before initialization. The context copies ops and types and
// owns self on success. Multiple types share one destroy call.
int bpftime_attach_ctx_register_ops(bpftime_attach_ctx *ctx, const int *types,
				    size_t count,
				    const struct bpftime_attach_ops *ops,
				    void *self);
// Use the global shared-memory handlers and runtime configuration.
int bpftime_attach_ctx_init_from_handlers(bpftime_attach_ctx *ctx,
					  int *failed_count);
int bpftime_attach_ctx_attach_uninstantiated(bpftime_attach_ctx *ctx);
// Detach keeps programs and event data. Destroy-all also releases them,
// retaining registered backends for the next session.
int bpftime_attach_ctx_detach_all(bpftime_attach_ctx *ctx);
int bpftime_attach_ctx_destroy_all(bpftime_attach_ctx *ctx);

#ifdef __cplusplus
}
#endif
