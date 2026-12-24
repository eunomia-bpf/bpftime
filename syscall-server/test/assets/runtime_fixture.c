// SPDX-License-Identifier: MIT
#include <attach_callback.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

atomic_bool process_attach_callbacks_suppressed;
bool enter_callback(void) { return bpftime_enter_callback(); }

static _Thread_local unsigned allocations;

#define COUNT_ALLOC(name, params, args) \
	void *__real_##name params; \
	void *__wrap_##name params \
	{ \
		allocations++; \
		return __real_##name args; \
	}

COUNT_ALLOC(malloc, (size_t n), (n))
COUNT_ALLOC(calloc, (size_t n, size_t size), (n, size))
COUNT_ALLOC(realloc, (void *p, size_t n), (p, n))

unsigned allocation_count(void) { return allocations; }

// Keep the platform-specific context layout on the native side.
void guarded_stack(void (*run)(void))
{
	size_t page = getpagesize();
	char *p = mmap(NULL, 3 * page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	ucontext_t ctx;
	if (p == MAP_FAILED || mprotect(p + page, page, PROT_READ | PROT_WRITE) ||
	    getcontext(&ctx))
		_exit(77);
	ctx.uc_stack = (stack_t){ .ss_sp = p + page, .ss_size = 4096 };
	ctx.uc_link = NULL;
	makecontext(&ctx, run, 0);
	setcontext(&ctx);
	_exit(77);
}
