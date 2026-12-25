#define _GNU_SOURCE
#include "inline_hook.h"
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern uint64_t recursive_fixture(uint64_t);
static atomic_int entered, release_worker, delivered, sending;
static unsigned returns;
_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "signal counters must be lock free");

static void park(ih_context *ctx, void *user) {
    (void)user;
    if (ctx->args[0] == 3) {
        atomic_store(&entered, 1);
        while (!atomic_load(&release_worker)) sched_yield();
    }
}

static void count(ih_context *ctx, void *user) {
    (void)ctx;
    (void)user;
    ++returns;
}

static void *worker(void *arg) {
    (void)arg;
    assert(recursive_fixture(3) == 3);
    return NULL;
}

static void interrupt(int sig) {
    int saved = errno;
    if (sig != SIGUSR1 || recursive_fixture(1) != 1) _exit(91);
    atomic_fetch_add(&delivered, 1);
    errno = saved;
}

static void *storm(void *arg) {
    pthread_t receiver = *(pthread_t *)arg;
    while (atomic_load(&sending)) {
        assert(!pthread_kill(receiver, SIGUSR1));
        sched_yield();
    }
    return NULL;
}

int main(void) {
    void *target = (void *)recursive_fixture;
    unsigned char original[32];
    memcpy(original, target, sizeof original);
    ih_site *s = NULL, *other = NULL;
    ih_options o = {.leave = count, .flags = IH_QUIESCENT};
    const uint64_t bad[] = {0, IH_LIVE | IH_QUIESCENT, IH_HOTPATCH | IH_QUIESCENT,
        IH_INT_ONLY | IH_FAST_ABI | IH_QUIESCENT, 64 | IH_QUIESCENT, UINT64_MAX};
    for (unsigned i = 0; i < sizeof bad / sizeof *bad; ++i) {
        o.flags = bad[i];
        assert(ih_attach(target, &o, &s) < 0 && !s);
        assert(!memcmp(target, original, sizeof original));
    }
    void *data[2] = {target, target};
    assert(ih_pointer_replace(NULL, target, NULL) == -22);
    assert(ih_pointer_replace((void **)((char *)data + 1), target, NULL) == -22);
    assert(ih_pointer_replace((void **)target, NULL, NULL) == -95);
    assert(data[0] == target && data[1] == target && !memcmp(target, original, sizeof original));

    o.flags = IH_QUIESCENT;
    assert(!ih_attach(target, &o, &s));
    assert(ih_attach(target, &o, &other) == -17 && !other);
    for (unsigned n = 21; n <= 96; ++n) {
        returns = 0;
        assert(recursive_fixture(n) == n && returns == (n < 22 ? n + 1 : 22));
        returns = 0;
        assert(recursive_fixture(1) == 1 && returns == 2);
    }
    assert(!ih_detach(s) && !ih_reclaim_quiescent(s));
    assert(!memcmp(target, original, sizeof original));
    o.leave = NULL;
    o.entry = park;
    assert(!ih_attach(target, &o, &other) && other != s);
    assert(ih_enable(s) == -22 && ih_detach(s) == -22);
    assert(ih_set_leave(s, NULL) == -22 && ih_reclaim_quiescent(s) == -22);

    struct sigaction sa = {.sa_handler = interrupt};
    sigemptyset(&sa.sa_mask);
    assert(!sigaction(SIGUSR1, &sa, NULL));
    pthread_t receiver, sender;
    assert(!pthread_create(&receiver, NULL, worker, NULL));
    while (!atomic_load(&entered)) sched_yield();
    atomic_store(&sending, 1);
    assert(!pthread_create(&sender, NULL, storm, &receiver));
    for (int i = 1; i <= 4; ++i) {
        while (atomic_load(&delivered) < 256 * i) sched_yield();
        pid_t child = fork();
        assert(child >= 0);
        if (!child) _exit(recursive_fixture(2) == 2 ? 0 : 1);
        int status;
        assert(waitpid(child, &status, 0) == child);
        assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    atomic_store(&sending, 0);
    assert(!pthread_join(sender, NULL));
    assert(!ih_detach(other) && ih_reclaim_quiescent(other) == -16);
    atomic_store(&release_worker, 1);
    assert(!pthread_join(receiver, NULL));
    assert(!ih_reclaim_quiescent(other));
    assert(!memcmp(target, original, sizeof original));
    printf("ABI negatives 15/15, return depth and overflow recovery 76/76, signals %d, forks 4/4\n",
           atomic_load(&delivered));
}
