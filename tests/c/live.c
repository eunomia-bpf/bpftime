#define _GNU_SOURCE
#include "inline_hook.h"
#include <assert.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static atomic_int running;
static void *worker(void *p) {
    (void)p;
    while (atomic_load(&running)) sched_yield();
    return NULL;
}
static void exercise(unsigned char *at, int rc, int call) {
    unsigned char saved[32];
    memcpy(saved, at, sizeof saved);
    sigset_t before, after;
    assert(!pthread_sigmask(SIG_SETMASK, NULL, &before));
    ih_options o = {.flags=IH_LIVE};
    ih_site *s = NULL;
    assert(ih_attach(at, &o, &s) == rc);
    assert(!pthread_sigmask(SIG_SETMASK, NULL, &after));
    for (int i = 1; i < NSIG; ++i)
        assert(sigismember(&before, i) == sigismember(&after, i));
    if (!rc) {
        if (call) ((void (*)(void))at)();
        assert(!ih_detach(s) && !ih_reclaim_quiescent(s));
    } else assert(!s);
    assert(!memcmp(saved, at, sizeof saved));
}
static void occupied(int sig) {
    (void)sig;
    _exit(99);
}

static void *blocked_one(void *arg) {
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGRTMAX);
    assert(!pthread_sigmask(SIG_BLOCK, &set, NULL));
    atomic_int *state = arg;
    atomic_store(state, 1);
    while (atomic_load(state) == 1) sched_yield();
    assert(!pthread_sigmask(SIG_UNBLOCK, &set, NULL));
    return NULL;
}

static void *blocked_all(void *arg) {
    sigset_t set;
    sigemptyset(&set);
    for (int sig = 37; sig <= SIGRTMAX; ++sig)
        sigaddset(&set, sig);
    assert(!pthread_sigmask(SIG_BLOCK, &set, NULL));
    atomic_int *state = arg;
    atomic_store(state, 1);
    while (atomic_load(state) == 1) sched_yield();
    /* A leftover queued signal would terminate us here. */
    assert(!pthread_sigmask(SIG_UNBLOCK, &set, NULL));
    return NULL;
}

static void signal_cases(unsigned char *code) {
    pthread_t t;
    atomic_int state = 0;
    struct sigaction old[NSIG], current, handler = {.sa_handler = occupied};
    /* Masking only SIGRTMAX falls back cleanly to a lower SIG_DFL RT signal. */
    assert(!pthread_create(&t, NULL, blocked_one, &state));
    while (!atomic_load(&state)) sched_yield();
    exercise(code, 0, 1);
    assert(!sigaction(SIGRTMAX, NULL, &current) && current.sa_handler == SIG_DFL);
    assert(!sigaction(SIGRTMAX - 1, NULL, &current) && current.sa_handler == SIG_DFL);
    atomic_store(&state, 2);
    assert(!pthread_join(t, NULL));

    /* Masking all candidate RT signals returns -EBUSY with zero queued signals. */
    state = 0;
    assert(!pthread_create(&t, NULL, blocked_all, &state));
    while (!atomic_load(&state)) sched_yield();
    exercise(code, -16, 0);
    for (int sig = 37; sig <= SIGRTMAX; ++sig)
        assert(!sigaction(sig, NULL, &current) && current.sa_handler == SIG_DFL);
    atomic_store(&state, 2);
    assert(!pthread_join(t, NULL));

    assert(!sigaction(SIGRTMAX, &handler, &old[SIGRTMAX]));
    exercise(code, 0, 1);
    for (int sig = SIGRTMIN + 3; sig < SIGRTMAX; ++sig)
        assert(!sigaction(sig, &handler, &old[sig]));
    exercise(code, -95, 0);
    /* An atomic window still works even with no spare signal. */
    exercise(code + 131, 0, 1);
    for (int sig = SIGRTMIN + 3; sig <= SIGRTMAX; ++sig) {
        assert(!sigaction(sig, &old[sig], &current));
        assert(current.sa_handler == occupied);
    }
}

static atomic_uchar entered, done;
static void *spin(void *arg) {
    ((void (*)(atomic_uchar *, atomic_uchar *))arg)(&entered, &done);
    return NULL;
}

static atomic_int hits;
static void count(ih_context *ctx, void *user) {
    (void)ctx;
    (void)user;
    atomic_fetch_add(&hits, 1);
}

__attribute__((noinline, noclone, patchable_function_entry(5)))
static void trigger(void) { __asm__ volatile(""); }

static void real_entries(pthread_t thread) {
    ih_options o = {.entry = count, .leave = count, .flags = IH_LIVE};
    ih_site *site = NULL;
    assert(!ih_attach((void *)trigger, &o, &site));
    trigger();
    assert(atomic_load(&hits) == 2);
    assert(!ih_detach(site));
#ifdef __GLIBC__
    ih_site *allocator = NULL;
    void *(*volatile allocate)(size_t) = malloc;
    assert(!ih_attach((void *)allocate, &o, &allocator));
    void *p = allocate(64);
    assert(p && atomic_load(&hits) >= 4);
    assert(!ih_detach(allocator));
    free(p);
#endif
    /* The calling thread and the trigger may share a code page with worker. */
    atomic_store(&running, 0);
    assert(!pthread_join(thread, NULL));
    assert(!ih_reclaim_quiescent(site));
#ifdef __GLIBC__
    assert(!ih_reclaim_quiescent(allocator));
#endif
}

int main(void) {
    size_t size = (size_t)sysconf(_SC_PAGESIZE);
    unsigned char *code = mmap(NULL, size, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(code != MAP_FAILED);
    memset(code, 0x90, size);
    code[5] = 0xc3;
    const unsigned char landing[] = {0xf3,0x0f,0x1e,0xfa,0x90,0x90,0x90,0x90,0x90,0xc3};
    memcpy(code + 32, landing, sizeof landing);
    const unsigned char prologue[] = {0xf3,0x0f,0x1e,0xfa,0x55,0x48,0x89,0xe5,0x5d,0xc3};
    memcpy(code + 64, prologue, sizeof prologue);
    /* movb $1,(%rdi) then a five-byte cmpb/je loop entirely in the window. */
    const unsigned char loop[] = {0xc6,0x07,1,0x80,0x3e,0,0x74,0xfb,0xc3};
    memcpy(code + 400, loop, sizeof loop);
    const unsigned char nops[4][8] = {
        {0x0f,0x1f,0x44,0,0}, {0x66,0x0f,0x1f,0x44,0,0},
        {0x0f,0x1f,0x80,0,0,0,0}, {0x0f,0x1f,0x84,0,0,0,0,0}};
    for (unsigned i = 0; i < 4; ++i) {
        unsigned char *at = code + 128 + i * 64 + 3 - i;
        memcpy(at, nops[i], 5 + i);
        at[5 + i] = 0xc3;
    }
    assert(!mprotect(code, size, PROT_READ | PROT_EXEC));
    exercise(code, 0, 1);
    exercise(code + 64, 0, 1);
    sigset_t mask, old;
    sigemptyset(&mask); sigaddset(&mask, SIGUSR1);
    assert(!pthread_sigmask(SIG_BLOCK, &mask, &old));
    exercise(code, 0, 1);
    assert(!pthread_sigmask(SIG_SETMASK, &old, NULL));
    pthread_t thread;
    atomic_store(&running, 1);
    assert(!pthread_create(&thread, NULL, worker, NULL));
    exercise(code, 0, 1);
    exercise(code + 64, 0, 1);
    for (unsigned i = 0; i < 4; ++i)
        exercise(code + 128 + i * 64 + 3 - i, 0, 1);
    exercise(code + 32, 0, 1);
    signal_cases(code);
    pthread_t spinner;
    assert(!pthread_create(&spinner, NULL, spin, code + 400));
    while (!atomic_load(&entered)) sched_yield();
    exercise(code + 403, -16, 0);
    atomic_store(&done, 1);
    assert(!pthread_join(spinner, NULL));
    exercise(code + 403, 0, 0);
    real_entries(thread);
    assert(!munmap(code, size));
    puts("Live NOP/prologue quiescence, signal masks, aligned 5/6/7/8B and thread quiescing passed");
}
