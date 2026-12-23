extern "C" {
#include "inline_hook.h"
}
#include <cassert>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <initializer_list>

static int destroyed, entries, leaves;
static std::jmp_buf escape_buf;

struct Scope {
    ~Scope() { ++destroyed; }
};

/* Isolate the target on its own executable page so static links never share a page. */
#define PROBE_ATTR __attribute__((noinline, aligned(16384), section("__TEXT,__ihunwind,regular,pure_instructions")))
extern "C" PROBE_ATTR int unwind_target(int n) {
    Scope guard;
    if (n == -999) {
        std::longjmp(escape_buf, 1);
    }
    if (n < -1) {
        return unwind_target(n + 1) - 1;
    }
    if (n == -1) {
        throw 42;
    }
    if (n > 0) {
        return unwind_target(n - 1) + 1;
    }
    return 7;
}

/* Keep the entire target page exclusive to unwind_target across static archive links. */
static __attribute__((used, noinline, section("__TEXT,__ihunwind,regular,pure_instructions")))
void unwind_target_page_pad(void) {
    __asm__ volatile(".space 16384");
}

static void on_enter(ih_context *, void *) { ++entries; }
static void on_leave(ih_context *, void *) { ++leaves; }

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    for (auto pc : {reinterpret_cast<void *>(ih_attach),
                    reinterpret_cast<void *>(ih_reclaim_quiescent)}) {
        unsigned char saved[16];
        std::memcpy(saved, pc, sizeof saved);
        /* Hooking code on verihook's own page must fail cleanly without dropping X on stubs. */
        ih_options self_opts{on_enter, nullptr, nullptr, nullptr, IH_QUIESCENT};
        ih_site *self_site = reinterpret_cast<ih_site *>(1);
        assert(ih_attach(pc, &self_opts, &self_site) == -13);
        assert(!std::memcmp(saved, pc, sizeof saved));
        assert(self_site == nullptr);
    }
    for (unsigned sf : {0u, static_cast<unsigned>(IH_STACK_FRAME)}) {
        for (unsigned mode : {0u, static_cast<unsigned>(IH_FAST_ABI), static_cast<unsigned>(IH_INT_ONLY)}) {
            for (bool pending : {false, true}) {
                ih_options opts{on_enter, pending ? on_leave : nullptr, nullptr, nullptr,
                                IH_QUIESCENT | mode | sf};
            ih_site *site = nullptr;
            int rc = ih_attach(reinterpret_cast<void *>(unwind_target), &opts, &site);
            assert(rc == 0 && site != nullptr);

            entries = leaves = destroyed = 0;
            int expected_calls = 0;

            /* 1. C++ exception unwind across return probes (shallow & beyond 22-slot TLS depth). */
            for (int i = 0; i < 40; ++i) {
                int depth = (i % 2) ? 24 : 3;
                expected_calls += depth + 3;
                try {
                    unwind_target(-depth);
                    assert(false);
                } catch (int value) {
                    assert(value == 42);
                }
                assert(unwind_target(2) == 9);
            }
            assert(entries == expected_calls);
            assert(destroyed == expected_calls);
            assert(leaves == (pending ? 120 : 0));

            /* 2. Non-local setjmp/longjmp across an active return probe must prune TLS cleanly. */
            for (int i = 0; i < 30; ++i) {
                if (!setjmp(escape_buf)) {
                    unwind_target(-999);
                    assert(false);
                }
                assert(unwind_target(0) == 7);
            }
            assert(entries == expected_calls + 60);
            assert(leaves == (pending ? 150 : 0));

            assert(ih_detach(site) == 0);
            assert(ih_reclaim_quiescent(site) == 0);
                std::printf("Darwin C++ unwind + longjmp sf=%u mode=%u pending=%d passed\n",
                            sf, mode, pending);
            }
        }
    }
    return 0;
}
