#include <inline_hook.h>

static int target(void) { return 42; }

static void count(ih_context *ctx, void *user) {
    (void)ctx;
    ++*(int *)user;
}

int main(void) {
    int hits = 0;
    void *slot = (void *)target;
    ih_site *site = 0;
    ih_options options = {.entry = count, .user = &hits, .flags = IH_LIVE};
    if (ih_got_attach(&slot, &options, &site))
        return 1;
    if (((int (*)(void))slot)() != 42 || hits != 1)
        return 2;
    if (ih_detach(site) || ih_reclaim_quiescent(site))
        return 3;
    return slot != (void *)target;
}
