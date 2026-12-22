// SPDX-License-Identifier: MIT
#include <attach_callback.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <pthread.h>

static atomic_uint calls;
#define WRAP(type, name, params, args) \
    extern type __real_##name params; \
    type __wrap_##name params { \
        if (signal_handler_depth) atomic_fetch_add(&calls, 1); \
        return __real_##name args; \
    }
WRAP(void *, malloc, (size_t n), (n))
WRAP(void *, calloc, (size_t n, size_t s), (n, s))
WRAP(void *, realloc, (void *p, size_t n), (p, n))
WRAP(void, free, (void *p), (p))
WRAP(void *, _Znwm, (size_t n), (n))
WRAP(int, pthread_mutex_lock, (pthread_mutex_t *p), (p))
WRAP(void *, __tls_get_addr, (void *p), (p))

unsigned audit_calls(bool control)
{
    if (control) {
        ++signal_handler_depth;
        void *p = malloc(32);
        __asm__ volatile("" : : "r"(p) : "memory");
        --signal_handler_depth;
        free(p);
    }
    return atomic_exchange(&calls, 0);
}
