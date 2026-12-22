// SPDX-License-Identifier: MIT
#pragma once
#include <bpftime_attach_ops.h>

#ifdef __cplusplus
extern "C" {
#endif
int bpftime_simple_check(int id, int expected, int type, bool valid);
int bpftime_simple_detach(int *active, int id);
bool bpftime_simple_attached(int id);

// One cooperative link. The caller supplies storage through context destruction
// and serializes triggers with attach and detach. Event data belongs to the context.
struct bpftime_simple {
	int type;
	int id;
	bpftime_attach_run_fn run;
	void *ctx;
	const void *argument;
};

static inline int bpftime_simple_attach(void *self, bpftime_attach_run_fn run,
					void *ctx, const void *data, int type)
{
	struct bpftime_simple *s = (struct bpftime_simple *)self;
	int rc = bpftime_simple_check(s->id, s->type, type, run && data);
	if (rc)
		return rc;
	s->run = run;
	s->ctx = ctx;
	s->argument = data;
	return s->id = 1;
}

static inline int bpftime_simple_remove(void *self, int id)
{
	struct bpftime_simple *s = (struct bpftime_simple *)self;
	int rc = bpftime_simple_detach(&s->id, id);
	if (!rc) {
		s->run = NULL;
		s->ctx = NULL;
		s->argument = NULL;
	}
	return rc;
}

static inline void bpftime_simple_destroy(void *self)
{
	struct bpftime_simple *s = (struct bpftime_simple *)self;
	bpftime_simple_remove(s, s->id);
}
#ifdef __cplusplus
}
#endif
