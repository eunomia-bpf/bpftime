#define _GNU_SOURCE
#include "inline_hook.h"
#include <assert.h>
#include <dlfcn.h>
#include <errno.h>
#include <link.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <pthread.h>
#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#define API(f) static __typeof__(&ih_##f) f
API(attach);
API(detach);
API(reclaim_quiescent);
API(got_find);

static jmp_buf escape;
static _Atomic int phase, entries, leaves, signals;
static ih_site *site;
static ih_options options;

__attribute__((noipa, section("probe"), aligned(65536), patchable_function_entry(16, 0)))
static int target(int action) {
    if (action == 1) longjmp(escape, 1);
    if (action == 2) {
        atomic_store(&phase, 1);
        while (atomic_load(&phase) == 1) sched_yield();
    }
    return 42;
}

static void enter(ih_context *c, void *user) { ++entries; }
static void leave(ih_context *c, void *user) {
    assert(c->retval == 42);
    ++leaves;
}

static void *small(void *unused) {
    errno = EDOM;
    assert(!attach(target, &options, &site));
    assert(target(0) == 42 && entries == 1 && leaves == 1);
    assert(!detach(site) && !reclaim_quiescent(site));
    assert(errno == EDOM);
    return NULL;
}

static void *park(void *unused) {
    assert(target(2) == 42);
    return NULL;
}

static void handler(int sig) {
    if (target(0) != 42) _exit(2);
    ++signals;
}

/* Deny just the target's RX restore on this thread. The caller retries
 * quiescent reclamation outside the filtered thread. */
static void *deny_restore(void *unused) {
    struct sock_filter rules[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_mprotect, 0, 5),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[0])),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (unsigned)(uintptr_t)target, 0, 3),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[2])),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, PROT_READ | PROT_EXEC, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EACCES),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog prog = {sizeof(rules) / sizeof(*rules), rules};
    assert(!prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0));
    assert(!prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog));
    site = NULL;
    assert(attach(target, &options, &site) == -EACCES && site);
    return NULL;
}

/* Private loader fixture exported by this test executable. No loader
 * structures are traversed while the test changes the synthetic list. */
struct r_debug _r_debug;
static void malformed(void) {
    Elf64_Ehdr h = {.e_ident = {0x7f,'E','L','F',2,1}, .e_phoff = 64,
                    .e_phentsize = 56, .e_phnum = 33};
    struct link_map link = {.l_name = "fixture", .l_addr = (uintptr_t)&h};
    _r_debug.r_map = &link;
    link.l_next = &link;
    void **slot = (void **)1;
    _r_debug.r_state = RT_ADD;
    assert(got_find("fixture", "x", &slot) == -16 && !slot);
    _r_debug.r_state = RT_CONSISTENT;
    assert(got_find("fixture", "x", &slot) == -95 && !slot);
    h.e_phnum = 1;
    h.e_phoff = UINT64_MAX;
    assert(got_find("fixture", "x", &slot) == -95 && !slot);
    h.e_ident[0] = 0;
    assert(got_find("fixture", "x", &slot) == -95 && !slot);
    _r_debug.r_map = NULL;
}

static void exercise(unsigned mode) {
    options = (ih_options){.entry = enter, .leave = leave, .flags = IH_QUIESCENT | mode};
    pthread_attr_t attr;
    pthread_t worker;
    entries = leaves = signals = phase = 0;
    assert(!pthread_attr_init(&attr));
    assert(!pthread_attr_setstacksize(&attr, 16384));
    assert(!pthread_create(&worker, &attr, small, NULL));
    assert(!pthread_join(worker, NULL));
    pthread_attr_destroy(&attr);
    assert(!pthread_create(&worker, NULL, deny_restore, NULL));
    assert(!pthread_join(worker, NULL));
    assert(!reclaim_quiescent(site) && target(0) == 42);

    assert(!attach(target, &options, &site));
    for (volatile int i = 0; i < 130; ++i) {
        if (!setjmp(escape)) {
            target(1);
            abort();
        }
        assert(target(0) == 42);
    }
    assert(entries == 261 && leaves == 131);
    assert(!raise(SIGUSR1));
    ualarm(1000, 0);
    while (signals != 2) assert(target(0) == 42);
    pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) _exit(target(0) == 42 ? 0 : 1);
    int status;
    assert(waitpid(pid, &status, 0) == pid && status == 0);
    assert(!pthread_create(&worker, NULL, park, NULL));
    while (!phase) sched_yield();
    assert(!detach(site) && reclaim_quiescent(site) == -16);
    phase = 2;
    assert(!pthread_join(worker, NULL));
    assert(!reclaim_quiescent(site));
    printf("C edges mode %u passed\n", mode);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    void *so = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!so) { fprintf(stderr,"%s\n",dlerror()); return 1; }
#define LOAD(f) assert((f = dlsym(so, "ih_" #f)))
    LOAD(attach);
    LOAD(detach);
    LOAD(reclaim_quiescent);
    LOAD(got_find);
    malformed();
    signal(SIGUSR1, handler);
    signal(SIGALRM, handler);
    exercise(0);
    exercise(IH_FAST_ABI);
    exercise(IH_INT_ONLY);
    dlclose(so);
}
