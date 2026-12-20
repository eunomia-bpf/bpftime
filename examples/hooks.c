#include "inline_hook.h"
#include <stdlib.h>

/* One caller. Build as an eagerly bound PIE with -fno-builtin-abs. */
static volatile unsigned hits;

static void count(ih_context *ctx, void *user) {
    (void)ctx;
    (void)user;
    ++hits;
}

/* Keep the page separate from the code executing during quiescent patching. */
__attribute__((noinline, aligned(65536), patchable_function_entry(8, 0)))
static int increment(int value) {
    return value + 1;
}

static int finish(ih_site *site) {
    return ih_detach(site) || ih_reclaim_quiescent(site);
}

int main(void) {
    ih_site *site = NULL;
    ih_options options = {.entry = count, .flags = IH_QUIESCENT};
    int (*volatile invoke)(int) = increment;
    if (ih_attach((void *)(uintptr_t)increment, &options, &site))
        return 1; /* Stop the demo on failure, retaining any recovery handle. */
    int value = invoke(6);
    if (finish(site) || value != 7 || hits != 1)
        return 2;

    void **slot = NULL;
    options.flags = IH_LIVE;
    if (ih_got_find("", "abs", &slot) || ih_got_attach(slot, &options, &site))
        return 3;
    volatile int input = -7;
    value = abs(input);
    return finish(site) || value != 7 || hits != 2;
}
