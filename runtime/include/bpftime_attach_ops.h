// SPDX-License-Identifier: MIT
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <errno.h>
#include <stdint.h>

#ifdef __cplusplus
typedef struct bpftime_attach_ctx bpftime_attach_ctx;
#define BPFTIME_ATTACH_NOEXCEPT noexcept
extern "C" {
#else
#define BPFTIME_ATTACH_NOEXCEPT
typedef struct bpftime_attach_ctx bpftime_attach_ctx;
#endif

typedef int (*bpftime_attach_run_fn)(void *ctx, void *memory, size_t size,
				     uint64_t *result) BPFTIME_ATTACH_NOEXCEPT;

// Helpers use the five-register BPF calling convention and must not unwind.
typedef uint64_t (*bpftime_attach_helper_fn)(uint64_t, uint64_t, uint64_t,
					     uint64_t,
					     uint64_t) BPFTIME_ATTACH_NOEXCEPT;
typedef int (*bpftime_helper_register_fn)(
	void *reg_ctx, unsigned index, const char *name,
	bpftime_attach_helper_fn fn) BPFTIME_ATTACH_NOEXCEPT;

// The backend borrows the callback context and event data until successful
// detach. Return a nonnegative local id on attach. A failed attach must
// retain no callback and leave no invocation in flight. Hooks must not unwind.
struct bpftime_attach_ops {
	int (*create_attach_with_ebpf_callback)(void *self,
						bpftime_attach_run_fn run,
						void *ctx, const void *data,
						int type);
	// The backend owns callback quiescence. Success means no callback
	// is running or can enter, including racing callers. Return -EBUSY
	// while active. On any error the runtime retains the link for retry.
	int (*detach_by_id)(void *self, int id);
	// Parse once per event. On success the runtime owns data until reset.
	int (*parse_private_data)(void *self, const char *arg, void **data);
	void (*free_private_data)(void *data);
	// Optional. A missing module check means always mapped.
	bool (*is_module_mapped)(void *self, const char *module);
	// Final cleanup must quiesce any hooks that resisted individual
	// detach during C++ destruction. C callers can retry failed detach.
	void (*destroy)(void *self);
	// Signal entry is currently supported only by the native trap backend.
	bool runs_in_signal_context;
	// Optional. Called before each program load. Propagate reg errors.
	// The callback and reg_ctx are borrowed only for this call. Helper
	// names and code must remain valid until the context is destroyed.
	int (*register_custom_helpers)(void *self,
				       bpftime_helper_register_fn reg,
				       void *reg_ctx);
	// Optional. Return the number of frames written or a negative error.
	int (*generate_stack)(void *self, uint64_t *frames, size_t max_frames);
};

// Each successful create acquires the same process context. Balance each
// with destroy. Detach-all and destroy-all affect all users of the context.
bpftime_attach_ctx *bpftime_attach_ctx_create(void) BPFTIME_ATTACH_NOEXCEPT;
// If detaching fails, return the error and leave the context live for retry.
int bpftime_attach_ctx_destroy(bpftime_attach_ctx *ctx) BPFTIME_ATTACH_NOEXCEPT;
// Register before initialization. The context copies ops and types and
// owns self on success. Multiple types share one destroy call. Registration
// is atomic across all types. Duplicate types or owners return -EEXIST,
// exceeding 64 types returns -ENOMEM, and signal backends return -ENOTSUP.
// On failure the caller retains ownership of any unregistered self.
int bpftime_attach_ctx_register_ops(bpftime_attach_ctx *ctx, const int *types,
				    size_t count,
				    const struct bpftime_attach_ops *ops,
				    void *self) BPFTIME_ATTACH_NOEXCEPT;
// Use the global shared-memory handlers and runtime configuration.
int bpftime_attach_ctx_init_from_handlers(
	bpftime_attach_ctx *ctx, int *failed_count) BPFTIME_ATTACH_NOEXCEPT;
int bpftime_attach_ctx_attach_uninstantiated(bpftime_attach_ctx *ctx)
	BPFTIME_ATTACH_NOEXCEPT;
// Detach keeps programs and event data. Destroy-all also releases them,
// retaining registered backends for the next session. An active callback
// returns -EBUSY from detach/reset/destroy. Retry after the callback exits.
int bpftime_attach_ctx_detach_all(bpftime_attach_ctx *ctx)
	BPFTIME_ATTACH_NOEXCEPT;
int bpftime_attach_ctx_destroy_all(bpftime_attach_ctx *ctx)
	BPFTIME_ATTACH_NOEXCEPT;

// One cooperative link. The caller supplies storage through context destruction
// and serializes triggers with attach and detach. Event data belongs to the context.
struct bpftime_simple {
	int type;
	int id;
	bpftime_attach_run_fn run;
	void *ctx;
	const void *argument;
};

static inline bool bpftime_simple_attached(int id)
{
	return id != -1;
}

static inline int bpftime_simple_attach(void *self, bpftime_attach_run_fn run,
					void *ctx, const void *data, int type)
{
	struct bpftime_simple *s = (struct bpftime_simple *)self;
	if (s->id != -1 || type != s->type)
		return -1;
	if (!run || !data)
		return -EINVAL;
	s->run = run;
	s->ctx = ctx;
	s->argument = data;
	return s->id = 1;
}

static inline int bpftime_simple_remove(void *self, int id)
{
	struct bpftime_simple *s = (struct bpftime_simple *)self;
	if (id == -1 || s->id != id)
		return -1;
	s->id = -1;
	s->run = NULL;
	s->ctx = NULL;
	s->argument = NULL;
	return 0;
}

static inline void bpftime_simple_destroy(void *self)
{
	struct bpftime_simple *s = (struct bpftime_simple *)self;
	bpftime_simple_remove(s, s->id);
}

#ifdef __cplusplus
}
#endif
#undef BPFTIME_ATTACH_NOEXCEPT
