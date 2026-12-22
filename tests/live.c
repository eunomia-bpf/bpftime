#define _GNU_SOURCE
#include "inline_hook.h"
#include <assert.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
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
int main(void) {
    size_t size = (size_t)sysconf(_SC_PAGESIZE);
    unsigned char *code = mmap(NULL, size, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(code != MAP_FAILED);
    memset(code, 0x90, size);
    code[16] = 0xc3;
    const unsigned char prologue[] = {0xf3,0x0f,0x1e,0xfa,0x55,0x48,0x89,0xe5,0xc3};
    memcpy(code + 64, prologue, sizeof prologue);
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
    exercise(code + 64, 0, 0);
    sigset_t mask, old;
    sigemptyset(&mask); sigaddset(&mask, SIGUSR1);
    assert(!pthread_sigmask(SIG_BLOCK, &mask, &old));
    exercise(code, 0, 1);
    assert(!pthread_sigmask(SIG_SETMASK, &old, NULL));
    pthread_t thread;
    atomic_store(&running, 1);
    assert(!pthread_create(&thread, NULL, worker, NULL));
    exercise(code, -95, 0);
    exercise(code + 64, -95, 0);
    for (unsigned i = 0; i < 4; ++i)
        exercise(code + 128 + i * 64 + 3 - i, 0, 1);
    atomic_store(&running, 0);
    assert(!pthread_join(thread, NULL));
    assert(!munmap(code, size));
    puts("Live NOP/prologue quiescence, signal masks, aligned 5/6/7/8B and thread rejection passed");
}
