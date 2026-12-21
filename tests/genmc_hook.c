// One serialized controller, two callers and one retained registry slot.
// The inline patch itself is outside C11. Use the GOT publication path.
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>

enum { PREPARED, ENABLED, DISABLED, RECLAIMED };
typedef struct {
    atomic_ulong enabled, active;
    _Atomic(int *) leave;
    unsigned index, target;
} Site;
static _Atomic(Site *) RETURN_SITES[1], got;
static int callback;
typedef struct {
    atomic_ulong depth, guard;
    struct { unsigned index, ret; } frames[64];
} Stack;
#define load(a, order) atomic_load_explicit(&(a), memory_order_##order)
#define store(a, x, order) atomic_store_explicit(&(a), x, memory_order_##order)

static int reserve(Stack *t) {
    unsigned i = atomic_fetch_add_explicit(&t->depth, 1, memory_order_relaxed);
    if (i < 64) return i;
    atomic_fetch_sub_explicit(&t->depth, 1, memory_order_relaxed);
    return -1;
}
static void release(Stack *t) {
    assert(load(t->depth, relaxed) > 0);
    atomic_fetch_sub_explicit(&t->depth, 1, memory_order_relaxed);
}
static int enter(Site *s, Stack *t, unsigned ret) {
    if (load(s->enabled, acquire) != ENABLED) return 0;
    atomic_fetch_add_explicit(&s->active, 1, memory_order_relaxed);
    assert(s->target == 42);
    if (load(s->leave, acquire) && !load(t->guard, relaxed)) {
        int i = reserve(t);
        if (i >= 0) {
            t->frames[i].index = s->index;
            t->frames[i].ret = ret;
            return 1;
        }
    }
    assert(atomic_fetch_sub_explicit(&s->active, 1, memory_order_release) > 0);
    return 0;
}
static int drain(Stack *t, unsigned ret) {
    unsigned n = load(t->depth, relaxed);
    assert(n && n <= 64);
    unsigned index = t->frames[n-1].index;
    assert(index == 0 && t->frames[n-1].ret == ret);
    Site *s = load(RETURN_SITES[index], acquire);
    assert(s && s->target == 42 && s->index == index);
    int *cb = load(s->leave, acquire);
    if (cb && !atomic_exchange_explicit(&t->guard, 1, memory_order_relaxed)) {
        assert(*cb == 7);
        store(t->guard, 0, relaxed);
    }
    release(t);
    assert(atomic_fetch_sub_explicit(&s->active, 1, memory_order_release) > 0);
    return cb != NULL;
}
static void *caller(void *arg) {
    Stack t;
    atomic_init(&t.depth, 0);
    atomic_init(&t.guard, 0);
    Site *s = load(got, acquire);
    if (s && enter(s, &t, 123)) drain(&t, 123);
    assert(!load(t.depth, relaxed));
    return arg;
}
static void toggle(Site *s, unsigned from, unsigned to) {
    assert(load(s->enabled, acquire) == from);
    store(s->enabled, to, release);
}
static int can_reclaim(Site *s, int quiescent) {
    unsigned active = load(s->active, acquire);
    unsigned state = load(s->enabled, acquire);
    return quiescent && state == DISABLED && active == 0;
}
static void swap(Site *from, Site *to) {
    int changed = atomic_compare_exchange_strong_explicit(
        &got, &from, to, memory_order_seq_cst, memory_order_acquire);
    assert(changed);
}
int main(void) {
    pthread_t a, b;
    pthread_create(&a, NULL, caller, NULL);
    Site *s = malloc(sizeof *s);
    s->index = 0;
    s->target = 42;
    atomic_init(&s->enabled, PREPARED);
    atomic_init(&s->active, 0);
    atomic_init(&s->leave, NULL);
    store(RETURN_SITES[0], s, release);
    store(s->enabled, ENABLED, release);
    swap(NULL, s);
    pthread_create(&b, NULL, caller, NULL);
    callback = 7;
    store(s->leave, &callback, release);
    // Force a pending return and the overflow rollback on the control thread.
    Stack t;
    atomic_init(&t.guard, 0);
    atomic_init(&t.depth, 63);
    assert(enter(s, &t, 99));
    assert(!enter(s, &t, 100) && load(t.depth, relaxed) == 64);
    toggle(s, ENABLED, DISABLED);
    assert(!can_reclaim(s, 0));
    assert(load(s->active, acquire) > 0);
    store(s->leave, NULL, release);
    toggle(s, DISABLED, ENABLED);
    assert(!drain(&t, 99) && load(t.depth, relaxed) == 63);
    toggle(s, ENABLED, DISABLED);
    assert(!can_reclaim(s, 0));
    // External quiescence also covers cached targets and pre-increment readers.
    pthread_join(a, NULL);
    pthread_join(b, NULL);
    assert(can_reclaim(s, 1));
    swap(s, NULL);
    store(s->enabled, RECLAIMED, release);
    free(s);
    return 0;
}
