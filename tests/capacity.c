#define _GNU_SOURCE
#include "inline_hook.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static void count(ih_context *c, void *u) { (void)c; ++*(unsigned *)u; }
int main(void) {
    enum { N = 128, STRIDE = 32 };
    size_t size = (size_t)sysconf(_SC_PAGESIZE) * 2;
    unsigned char *code = mmap(NULL, size, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(code != MAP_FAILED);
#ifdef __x86_64__
    const unsigned char body[] = {0x0f,0x1f,0x84,0,0,0,0,0,0xb8,42,0,0,0,0xc3};
#else
    const unsigned body[] = {0xd503201f,0xd2800540,0xd65f03c0};
#endif
    for (unsigned i = 0; i < N; ++i) memcpy(code + i * STRIDE, body, sizeof body);
    __builtin___clear_cache((char *)code, (char *)code + size);
    assert(!mprotect(code, size, PROT_READ | PROT_EXEC));
    ih_site *sites[N];
    unsigned hits[N] = {0};
    for (unsigned i = 0; i < N; ++i) {
        ih_options o = {.entry=count, .leave=count, .user=&hits[i], .flags=IH_LIVE};
        assert(!ih_attach(code + i * STRIDE, &o, &sites[i]));
    }
    for (unsigned i = 0; i < N; ++i) {
        unsigned (*f)(void) = (void *)(code + i * STRIDE);
        assert(f() == 42 && hits[i] == 2);
        assert(!ih_detach(sites[i]) && !ih_reclaim_quiescent(sites[i]));
        assert(!memcmp(code + i * STRIDE, body, sizeof body) && f() == 42);
    }
    assert(!munmap(code, size));
    puts("128 distinct inline sites: attach/call/return/detach/reclaim passed");
}
