#include "inline_hook.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <pthread.h>

typedef long (*operation)(long);
extern long probe(long);
/* Isolate the target from executing test and library code, including static links. */
__asm__(".section __TEXT,__ihprobe,regular,pure_instructions\n"
#ifdef __arm64__
        ".p2align 14\n.globl _probe\n_probe:\n"
        "nop\nadd x0,x0,#5\nret\n"
#else
        ".p2align 12\n.globl _probe\n_probe:\n"
        ".byte 0x0f,0x1f,0x84,0,0,0,0,0\nleaq 5(%rdi),%rax\nretq\n"
        ".globl _call_window\n_call_window:\n.byte 0xff,0xd0,0x90,0x90,0x90\n"
#endif
        ".space 16384\n.text\n");
static long twice(long x) { return 2*x; }
static _Thread_local unsigned entries, leaves;
static void entry(ih_context *c, void *user) {
    assert(user == &probe && c->ip == (uintptr_t)probe);
    assert(c->args[0] == 7 || c->args[0] == 9);
    entries++;
    if (c->args[0] == 9) {
        c->override_value = 41;
        c->overridden = 1;
    }
}
static void leave(ih_context *c, void *user) {
    assert(user == &probe && c->retval == 12);
    leaves++;
}
static void *worker(void *unused) {
    (void)unused;
    assert(probe(7) == 12 && entries == 1 && leaves == 1);
    return NULL;
}
static void drop(ih_site *s) {
    assert(!ih_detach(s) && !ih_reclaim_quiescent(s));
    assert(ih_enable(s) < 0);
}
int main(void) {
    unsigned char original[32];
    memcpy(original, probe, sizeof original);
    ih_options o = {.entry = entry, .user = probe, .flags = IH_QUIESCENT | IH_FAST_ABI | IH_INT_ONLY};
    ih_site *s = NULL;
    assert(ih_attach(probe, &o, &s) == -22 && !s);
#ifdef __x86_64__
    extern const unsigned char call_window[];
    o.flags = IH_QUIESCENT;
    assert(ih_attach((void *)call_window, &o, &s) == -95 && !s);
    assert(!memcmp(call_window, "\xff\xd0\x90\x90\x90", 5));
#endif
    void *slot = probe;
    void **found = &slot;
    assert(ih_got_find("", "probe", &found) == -95 && !found);
    assert(ih_pointer_replace(&slot, twice, probe) == -17 && slot == probe);
    assert(!ih_pointer_replace(&slot, probe, twice) && ((operation)slot)(7) == 14);
    assert(!ih_pointer_replace(&slot, twice, probe));
    assert(ih_pointer_replace((void **)probe, NULL, twice) == -95);
    for (unsigned mode = 0; mode <= IH_INT_ONLY; mode += 8) {
        entries = leaves = 0;
        o.flags = IH_QUIESCENT | mode;
        int rc = ih_attach(probe, &o, &s);
        if (rc) fprintf(stderr, "attach mode %u returned %d\n", mode, rc);
        assert(!rc && s && probe(7) == 12 && entries == 1 && !leaves);
        assert(!ih_set_leave(s, leave));
        assert(probe(7) == 12 && entries == 2 && leaves == 1);
        assert(probe(9) == 41 && entries == 3 && leaves == 1);
        pthread_t thread;
        assert(!pthread_create(&thread, NULL, worker, NULL));
        assert(!pthread_join(thread, NULL));
        assert(!ih_detach(s) && probe(9) == 14 && entries == 3);
        assert(!ih_enable(s) && !ih_set_leave(s, NULL));
        assert(probe(7) == 12 && entries == 4 && leaves == 1);
        drop(s);
        assert(!memcmp(probe, original, sizeof original));
        printf("mode %u entry, leave, override, thread, toggle and reclaim passed\n", mode);
    }
    o.flags = IH_LIVE;
    o.leave = leave;
    entries = leaves = 0;
    assert(!ih_got_attach(&slot, &o, &s));
    assert(((operation)slot)(7) == 12 && entries == 1 && leaves == 1);
    drop(s);
    assert(slot == probe);
    puts("slot callbacks, pointer replacement and negatives passed");
    int rc = ih_attach(probe, &o, &s);
    if (rc == -13) {
        assert(!s && !memcmp(probe, original, sizeof original) && probe(9) == 14);
        puts("live text write denied by platform, target unchanged");
    } else {
        assert(!rc && probe(7) == 12 && entries == 2 && leaves == 2);
        drop(s);
        assert(!memcmp(probe, original, sizeof original));
        puts("live text patch and restore passed");
    }
}
